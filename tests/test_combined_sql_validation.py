from src.agents.reflection_agent import (
    ReflectionAgent
)

from src.utils.sql_semantic_validator import (
    SQLSemanticValidator
)


def main():

    print("\n=== COMBINED SQL VALIDATION TESTS ===")

    validator = SQLSemanticValidator(
        dialect="sqlite"
    )

    passed = 0

    # =============================================
    # TEST SEMANTIC CONTEXT
    # =============================================

    semantic_context = {
        "tables": [
            {
                "table": "studyBPoR",
                "validation_rules": [
                    {
                        "rule_id": "BPOR_002",
                        "description": (
                            "Use deterministic ordering."
                        ),
                        "mandatory": True,
                        "applies_to": [
                            "paginated_record_list"
                        ],
                        "validation_type": (
                            "required_order_by"
                        ),
                        "column": "idtrial",
                    },
                    {
                        "rule_id": "BPOR_004",
                        "description": (
                            "Verify clinical relevance."
                        ),
                        "mandatory": True,
                        "applies_to": [
                            "clinical_discovery"
                        ],
                        "validation_type": "semantic",
                    },
                ],
            }
        ]
    }

    question_intents = [
        "record_list",
        "paginated_record_list",
        "clinical_discovery",
    ]

    # =============================================
    # SQL QUERY WITH MISSING ORDER BY
    # =============================================

    sql_query = """
        SELECT
            idtrial,
            trialIdentifyingNumber,
            condition
        FROM studyBPoR
        WHERE condition LIKE '%diabetic retinopathy%'
        LIMIT 25
    """

    deterministic_result = validator.validate(
        sql_query=sql_query,
        semantic_context=semantic_context,
        question_intents=question_intents,
    )

    # =============================================
    # SIMULATED LLM VALIDATION
    # =============================================

    # The LLM incorrectly approves the ordering rule.
    # The semantic assessment is simulated.

    llm_checks = [
        {
            "rule_id": "BPOR_002",
            "rule": "Use deterministic ordering.",
            "status": "PASS",
            "evidence": "The query uses LIMIT 25.",
        },
        {
            "rule_id": "BPOR_004",
            "rule": "Verify clinical relevance.",
            "status": "PASS",
            "evidence": (
                "Simulated semantic assessment."
            ),
        },
    ]

    consolidated = (
        ReflectionAgent._consolidate_rule_checks(
            deterministic_checks=(
                deterministic_result[
                    "all_rule_checks"
                ]
            ),
            llm_checks=llm_checks,
        )
    )

    results = {
        check["rule_id"]: check
        for check in consolidated
    }

    # =============================================
    # T01: DETERMINISTIC FAILURE PRESERVED
    # =============================================

    assert results["BPOR_002"]["status"] == "FAIL", (
        "The LLM incorrectly overrode a "
        "deterministic failure."
    )

    passed += 1

    print(
        "T01: Deterministic failure preserved - PASS"
    )

    # =============================================
    # T02: SEMANTIC DELEGATION
    # =============================================

    assert results["BPOR_004"]["status"] == "PASS", (
        "The delegated semantic rule was not resolved."
    )

    assert (
        results["BPOR_004"]["validation_method"]
        == "llm_semantic"
    )

    passed += 1

    print(
        "T02: Semantic delegation - PASS"
    )

    # =============================================
    # T03: MANDATORY FAILURE TAKES PRECEDENCE
    # =============================================

    overall_status = (
        validator.derive_mandatory_rule_compliance(
            consolidated,
            rule_context_complete=True,
        )
    )

    assert overall_status == "FAIL", (
        "Mandatory rule compliance must be FAIL "
        "when a mandatory rule is violated."
    )

    passed += 1

    print(
        "T03: Mandatory rule compliance - PASS"
    )

    # =============================================
    # T04: CORRECTED SQL ACCEPTED
    # =============================================

    corrected_query = sql_query.replace(
        "LIMIT 25",
        "ORDER BY idtrial LIMIT 25"
    )

    corrected_result = validator.validate(
        sql_query=corrected_query,
        semantic_context=semantic_context,
        question_intents=question_intents,
    )

    corrected_checks = (
        ReflectionAgent._consolidate_rule_checks(
            deterministic_checks=(
                corrected_result[
                    "all_rule_checks"
                ]
            ),
            llm_checks=llm_checks,
        )
    )

    corrected_status = (
        validator.derive_mandatory_rule_compliance(
            corrected_checks,
            rule_context_complete=True,
        )
    )

    assert corrected_status == "PASS", (
        "The corrected SQL should satisfy "
        "both test rules."
    )

    passed += 1

    print(
        "T04: Corrected SQL accepted - PASS"
    )

    # =============================================
    # T05: MISSING SEMANTIC ASSESSMENT
    # =============================================

    unresolved_checks = (
        ReflectionAgent._consolidate_rule_checks(
            deterministic_checks=(
                corrected_result[
                    "all_rule_checks"
                ]
            ),
            llm_checks=[],
        )
    )

    unresolved_status = (
        validator.derive_mandatory_rule_compliance(
            unresolved_checks,
            rule_context_complete=True,
        )
    )

    assert unresolved_status == "UNKNOWN", (
        "A missing semantic assessment must "
        "remain unresolved."
    )

    passed += 1

    print(
        "T05: Missing semantic evidence - PASS"
    )

    # =============================================
    # TEST SUMMARY
    # =============================================

    print("\n=== TEST SUMMARY ===")

    print(f"Passed: {passed}/5")


if __name__ == "__main__":
    main()