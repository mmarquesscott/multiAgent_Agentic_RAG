import json
from pathlib import Path
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY

from src.utils.semantic_context_selector import (
    SemanticContextSelector
)

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)
normalizer = SemanticQueryExpander(
    terminology=DOMAIN_TERMINOLOGY
)

# Use the working SemanticQueryExpander import
# from test_semantic_query_expander.py.
#
# Also import DOMAIN_TERMINOLOGY from its actual
# location in your project.


def test_semantic_normalisation_integration():

    project_root = Path(__file__).resolve().parents[1]

    semantic_layer_path = (
        project_root
        / "data"
        / "semantic_layers"
        / "cpms_semantic_layer.json"
    )

    selector = SemanticContextSelector(
        semantic_layer_path
    )

    normalizer = SemanticQueryExpander(
        terminology=DOMAIN_TERMINOLOGY
    )

    questions = [
        "How many participants were recruited for study 59280?",

        "How many participants recruited for study 59280?",

        "What was the recruitment count for study 59280?",

        "What was the participant recruitment for study 59280?",

        "How many participants were recruited for study 59280 "
        "from April to June in the year 2026?",
    ]

    passed = 0
    total_selected_metrics = 0
    total_relevant_metrics = 0

    expected_metric = "participant_recruitment_count"

    for index, question in enumerate(questions, start=1):

        query_info = normalizer.expand(question)

        canonical_concepts = query_info.get(
            "canonical_concepts", []
        )

        semantic_context = selector.get_context(
            question=query_info["original_query"],
            sql_query="",
            canonical_concepts=canonical_concepts,
        )

        context = json.loads(semantic_context)

        tables = [
            table["table"]
            for table in context["tables"]
        ]

        metrics = {
            metric["name"]
            for table in context["tables"]
            for metric in table.get("metrics", [])
        }

        relevant_metrics = metrics.intersection(
            {expected_metric}
        )

        total_selected_metrics += len(metrics)
        total_relevant_metrics += len(relevant_metrics)

        success = (
            "StudyParticipantActivity" in tables
            and expected_metric in metrics
        )

        passed += int(success)

        print("\n" + "=" * 60)

        print("Test:", index)
        print("Original question:", question)

        print(
            "Expanded question:",
            query_info["expanded_query"]
        )

        print("Canonical concepts:", canonical_concepts)

        print("Selected tables:", tables)
        print("Selected metrics:", sorted(metrics))

        print(
            "Context size:",
            len(semantic_context),
            "characters"
        )

        print("Result:", "PASS" if success else "FAIL")

    # ---------------------------------------------------------
    # Evaluation metrics
    # ---------------------------------------------------------

    precision = (
        total_relevant_metrics / total_selected_metrics
        if total_selected_metrics
        else 0
    )

    recall = (
        total_relevant_metrics / len(questions)
        if questions
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    print("\n=== SEMANTIC INTEGRATION EVALUATION ===")

    print("Total tests:", len(questions))
    print("Passed:", passed)
    print("Failed:", len(questions) - passed)

    print(f"Retrieval success: {passed / len(questions):.2%}")
    print(f"Metric precision: {precision:.2%}")
    print(f"Metric recall: {recall:.2%}")
    print(f"Metric F1-score: {f1:.2%}")

    assert passed == len(questions)


if __name__ == "__main__":

    test_semantic_normalisation_integration()