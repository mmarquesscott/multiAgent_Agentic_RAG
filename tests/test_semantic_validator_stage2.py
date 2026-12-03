
from src.utils.sql_semantic_validator import SQLSemanticValidator


validator = SQLSemanticValidator(dialect="sqlite")


# ============================================================
# VALIDATION RULES
# ============================================================

row_count_rule = {
    "rule_id": "RECRUITMENT_COUNT_001",
    "description": "Count participant activity records.",
    "validation_type": "row_count",
    "table": "StudyParticipantActivity",
    "mandatory": True
}

distinct_rule = {
    "rule_id": "UNIQUE_STUDIES_001",
    "description": "Count distinct studies with activity.",
    "validation_type": "distinct_aggregation",
    "table": "StudyParticipantActivity",
    "column": "StudyId",
    "mandatory": True
}


# ============================================================
# TEST CASES
# ============================================================

tests = [
    (
        "RC01",
        "Correct row count",
        "SELECT COUNT(*) FROM StudyParticipantActivity",
        row_count_rule,
        "PASS",
        "deterministic"
    ),
    (
        "RC02",
        "Equivalent COUNT(1)",
        "SELECT COUNT(1) FROM StudyParticipantActivity",
        row_count_rule,
        "PASS",
        "deterministic"
    ),
    (
        "RC03",
        "Incorrect distinct participant count",
        """
        SELECT COUNT(DISTINCT ParticipantCode)
        FROM StudyParticipantActivity
        """,
        row_count_rule,
        "FAIL",
        "deterministic"
    ),
    (
        "RC04",
        "Incorrect distinct study count",
        """
        SELECT COUNT(DISTINCT StudyId)
        FROM StudyParticipantActivity
        """,
        row_count_rule,
        "FAIL",
        "deterministic"
    ),
    (
        "RC05",
        "Nullable column count",
        """
        SELECT COUNT(ParticipantCode)
        FROM StudyParticipantActivity
        """,
        row_count_rule,
        "UNKNOWN",
        "llm_required"
    ),
    (
        "RC06",
        "Potential join duplication",
        """
        SELECT COUNT(*)
        FROM StudyParticipantActivity a
        JOIN StudySpecialty s
            ON a.StudyId = s.StudyId
        """,
        row_count_rule,
        "UNKNOWN",
        "llm_required"
    ),
    (
        "RC07",
        "Correlated EXISTS",
        """
        SELECT COUNT(*)
        FROM StudyParticipantActivity a
        WHERE EXISTS (
            SELECT 1
            FROM StudySpecialty s
            WHERE s.StudyId = a.StudyId
              AND s.Specialty = 'Cancer'
              AND s.IsManagingSpecialty = 1
        )
        """,
        row_count_rule,
        "PASS",
        "deterministic"
    ),
    (
        "DA01",
        "Correct distinct study count",
        """
        SELECT COUNT(DISTINCT StudyId)
        FROM StudyParticipantActivity
        """,
        distinct_rule,
        "PASS",
        "deterministic"
    ),
    (
        "DA02",
        "Distinct count with alias",
        """
        SELECT COUNT(DISTINCT a.StudyId)
        FROM StudyParticipantActivity a
        """,
        distinct_rule,
        "PASS",
        "deterministic"
    ),
    (
        "DA03",
        "Incorrect row count",
        """
        SELECT COUNT(*)
        FROM StudyParticipantActivity
        """,
        distinct_rule,
        "FAIL",
        "deterministic"
    ),
    (
        "DA04",
        "Incorrect distinct column",
        """
        SELECT COUNT(DISTINCT ParticipantCode)
        FROM StudyParticipantActivity
        """,
        distinct_rule,
        "FAIL",
        "deterministic"
    ),
    (
        "DA05",
        "Non-distinct column count",
        """
        SELECT COUNT(StudyId)
        FROM StudyParticipantActivity
        """,
        distinct_rule,
        "UNKNOWN",
        "llm_required"
    ),
    (
        "DA06",
        "Equivalent CTE aggregation",
        """
        WITH UniqueStudies AS (
            SELECT DISTINCT StudyId
            FROM StudyParticipantActivity
            WHERE StudyId IS NOT NULL
        )
        SELECT COUNT(*) FROM UniqueStudies
        """,
        distinct_rule,
        "UNKNOWN",
        "llm_required"
    )
]


# ============================================================
# TEST EXECUTION
# ============================================================

def run_tests():

    passed = 0
    failed = 0

    print("=== DETERMINISTIC AGGREGATION VALIDATION ===")

    for (
        test_id,
        description,
        sql,
        rule,
        expected_status,
        expected_method
    ) in tests:

        parsed = validator.parse_sql(sql)

        result = validator.validate_rule(
            parsed_query=parsed,
            rule=rule,
            question_intents=["aggregate_count"]
        )

        actual_status = result["status"]
        actual_method = result["validation_method"]

        success = (
            actual_status == expected_status
            and actual_method == expected_method
        )

        if success:
            passed += 1
        else:
            failed += 1

        test_result = "PASSED" if success else "FAILED"

        print(f"\n{test_id}: {test_result}")
        print("Description:", description)
        print("SQL:", " ".join(sql.split()))

        print(
            "Expected:",
            expected_status,
            expected_method
        )

        print(
            "Actual:",
            actual_status,
            actual_method
        )

        print("Evidence:", result["evidence"])

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print("\n=== FINAL TEST RESULTS ===")
    print("Total tests:", len(tests))
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        f"Success rate: {passed / len(tests) * 100:.2f}%"
    )

    assert failed == 0, "Aggregation validation tests failed."


if __name__ == "__main__":
    run_tests()
