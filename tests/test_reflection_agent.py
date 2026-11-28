import json
from pathlib import Path

from src.agents.reflection_agent import ReflectionAgent
from src.utils.semantic_context_selector import (
    SemanticContextSelector
)


def test_reflection_agent():

    agent = ReflectionAgent()

    project_root = Path(__file__).resolve().parents[1]

    semantic_layer_path = (
        project_root
        / "data"
        / "semantic_layers"
        / "cpms_semantic_layer.json"
    )

    semantic_selector = SemanticContextSelector(
        semantic_layer_path
    )

    print("\n=== SEMANTIC LAYER ===")
    print("Path:", semantic_layer_path)
    print("File exists:", semantic_layer_path.exists())

    valid_query = """
    SELECT COUNT(DISTINCT SiteName)
    FROM StudyParticipantActivity
    WHERE StudyId = 59280
        AND SiteName IS NOT NULL
        AND TRIM(SiteName) <> '';
    """

    incomplete_query = """
    SELECT COUNT(DISTINCT SiteName)
    FROM StudyParticipantActivity
    WHERE StudyId = 59280;
    """

    tests = [
        {
            "id": "R01",
            "question": (
                "How many sites have recorded "
                "participant activity for study 59280?"
            ),
            "sql_query": valid_query,
            "sql_context": "Result: [(5,)]",
            "sql_executed": True,
            "proposed_answer": (
                "Five distinct sites have recorded "
                "participant activity."
            ),
            "expected": "FULL",
        },
        {
            "id": "R02",
            "question": (
                "How many sites are currently "
                "recruiting for study 59280?"
            ),
            "sql_query": valid_query,
            "sql_context": "Result: [(5,)]",
            "sql_executed": True,
            "proposed_answer": (
                "Five sites are currently recruiting."
            ),
            "expected": "PARTIAL",
        },
        {
            "id": "R03",
            "question": (
                "How many sites have recorded "
                "participant activity for study 59280?"
            ),
            "sql_query": incomplete_query,
            "sql_context": "Result: [(5,)]",
            "sql_executed": True,
            "proposed_answer": (
                "Five sites have recorded activity."
            ),
            "expected": "PARTIAL",
        },
        {
            "id": "R04",
            "question": (
                "How many sites are recruiting "
                "for study 59280?"
            ),
            "sql_query": "",
            "sql_context": "",
            "sql_executed": False,
            "proposed_answer": "",
            "expected": "NONE",
        },
        {
            "id": "R05",
            "question": (
                "How many sites have recorded "
                "participant activity for study 59280?"
            ),
            "sql_query": valid_query,
            "sql_context": "Result: [(5,)]",
            "sql_executed": True,
            "proposed_answer": (
                "Eight sites have recorded activity."
            ),
            "expected": "PARTIAL",
        },
    ]

    passed = 0

    semantic_checks_total = 0
    semantic_checks_passed = 0

    expected_rule_ids = {
        "SITE_COUNT_001",
        "SITE_COUNT_002",
        "SITE_COUNT_003",
    }

    for test in tests:

        print("\n" + "=" * 60)
        print("TEST:", test["id"])
        print("Question:", test["question"])
        print("SQL query:", test["sql_query"])

        # --------------------------------------------
        # 1. Retrieve the relevant semantic context
        # --------------------------------------------

        semantic_context = semantic_selector.get_context(
            question=test["question"],
            sql_query=test["sql_query"]
        )

        print("\n=== SELECTED SEMANTIC CONTEXT ===")
        print(semantic_context)

        # --------------------------------------------
        # 2. Convert the semantic context into a dict
        # --------------------------------------------

        context_data = json.loads(semantic_context)

        selected_metrics = []

        for table in context_data.get("tables", []):

            selected_metrics.extend(
                table.get("metrics", [])
            )

        print("\n=== SELECTED METRICS ===")

        if not selected_metrics:
            print("No metrics retrieved.")

        for metric in selected_metrics:
            print(metric.get("name"))

        # --------------------------------------------
        # 3. Find the expected site activity metric
        # --------------------------------------------

        site_metric = next(
            (
                metric
                for metric in selected_metrics
                if metric.get("name")
                == "unique_sites_with_activity"
            ),
            None
        )

        # --------------------------------------------
        # 4. Verify metric and mandatory rule retrieval
        # --------------------------------------------

        # R01, R03 and R05 explicitly request
        # the recorded site activity metric.

        if test["id"] in {"R01", "R03", "R05"}:

            semantic_checks_total += 1

            print("\n=== SITE METRIC VERIFICATION ===")

            if site_metric is None:

                print("Metric found: NO")

                print(
                    "Semantic context verification: FAIL"
                )

            else:

                print("Metric found: YES")

                print(
                    "Metric name:",
                    site_metric.get("name")
                )

                print(
                    "Aggregation:",
                    site_metric.get("aggregation")
                )

                print(
                    "Default filter:",
                    site_metric.get("default_filter")
                )

                rules = site_metric.get(
                    "validation_rules", []
                )

                print(
                    "Number of validation rules:",
                    len(rules)
                )

                retrieved_rule_ids = {
                    rule.get("rule_id")
                    for rule in rules
                    if rule.get("mandatory") is True
                }

                print("\n=== MANDATORY RULE VERIFICATION ===")

                for rule_id in sorted(expected_rule_ids):

                    if rule_id in retrieved_rule_ids:
                        print(f"{rule_id}: FOUND")

                    else:
                        print(f"{rule_id}: MISSING")

                missing_rules = (
                    expected_rule_ids
                    - retrieved_rule_ids
                )

                all_rules_retrieved = not missing_rules

                print(
                    "All required rules retrieved:",
                    all_rules_retrieved
                )

                if all_rules_retrieved:

                    semantic_checks_passed += 1

                    print(
                        "Semantic context verification: PASS"
                    )

                else:

                    print(
                        "Missing mandatory rules:",
                        sorted(missing_rules)
                    )

                    print(
                        "Semantic context verification: FAIL"
                    )

        # --------------------------------------------
        # 5. Evaluate the evidence using ReflectionAgent
        # --------------------------------------------

        grade = agent.grade_context(
            question=test["question"],
            sql_query=test["sql_query"],
            sql_context=test["sql_context"],
            semantic_context=semantic_context,
            sql_executed=test["sql_executed"],
            proposed_answer=test["proposed_answer"],
        )

        # --------------------------------------------
        # 6. Compare expected and actual grades
        # --------------------------------------------

        success = grade == test["expected"]

        passed += int(success)

        print("\n=== TEST RESULT ===")
        print("TEST:", test["id"])
        print("Question:", test["question"])
        print("Expected grade:", test["expected"])
        print("Actual grade:", grade)
        print("Result:", "PASS" if success else "FAIL")

    # --------------------------------------------
    # 7. Semantic context retrieval evaluation
    # --------------------------------------------

    print("\n" + "=" * 60)
    print("=== SEMANTIC CONTEXT EVALUATION ===")

    print(
        "Total semantic checks:",
        semantic_checks_total
    )

    print(
        "Passed:",
        semantic_checks_passed
    )

    print(
        "Failed:",
        semantic_checks_total
        - semantic_checks_passed
    )

    if semantic_checks_total > 0:

        semantic_accuracy = (
            semantic_checks_passed
            / semantic_checks_total
        )

        print(
            f"Semantic context accuracy: "
            f"{semantic_accuracy:.2%}"
        )

    # --------------------------------------------
    # 8. Reflection evaluation
    # --------------------------------------------

    print("\n=== REFLECTION EVALUATION ===")

    print("Total tests:", len(tests))
    print("Passed:", passed)
    print("Failed:", len(tests) - passed)

    print(
        f"Reflection accuracy: "
        f"{passed / len(tests):.2%}"
    )

    # --------------------------------------------
    # 9. Final assertions
    # --------------------------------------------

    assert semantic_checks_passed == semantic_checks_total, (
        "One or more semantic context retrieval "
        "tests failed."
    )

    assert passed == len(tests), (
        "One or more reflection tests failed."
    )


if __name__ == "__main__":
    test_reflection_agent()