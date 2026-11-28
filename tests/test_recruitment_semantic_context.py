import json
from pathlib import Path

from src.utils.semantic_context_selector import (
    SemanticContextSelector
)


def test_recruitment_semantic_context():

    project_root = Path(__file__).resolve().parents[1]

    selector = SemanticContextSelector(
        project_root
        / "data"
        / "semantic_layers"
        / "cpms_semantic_layer.json"
    )

    questions = [
        "How many participants were recruited for study 59280?",
        "How many participants recruited for study 59280?",
        "What was the recruitment count for study 59280?",
        "What was the participant recruitment for study 59280?",
        "How many participants were recruited for study 59280 "
        "from April to June in the year 2026?"
    ]

    passed = 0

    for question in questions:

        context = selector.get_context(
            question=question,
            sql_query=""
        )

        data = json.loads(context)

        tables = [
            table.get("table")
            for table in data.get("tables", [])
        ]

        metrics = [
            metric.get("name")
            for table in data.get("tables", [])
            for metric in table.get("metrics", [])
        ]

        table_found = (
            "StudyParticipantActivity" in tables
        )

        metric_found = (
            "participant_recruitment_count" in metrics
        )

        success = table_found and metric_found

        passed += int(success)

        print("\n" + "=" * 60)
        print("Question:", question)
        print("Selected tables:", tables)
        print("Selected metrics:", metrics)
        print("Relevant table found:", table_found)
        print("Relevant metric found:", metric_found)
        print("Result:", "PASS" if success else "FAIL")

    print("\n=== SEMANTIC RETRIEVAL EVALUATION ===")
    print("Total questions:", len(questions))
    print("Passed:", passed)
    print("Failed:", len(questions) - passed)
    print(f"Accuracy: {passed / len(questions):.2%}")

    assert passed == len(questions)


if __name__ == "__main__":
    test_recruitment_semantic_context()