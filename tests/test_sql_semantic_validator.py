
import json
from pathlib import Path
from collections import Counter

from src.utils.sql_semantic_validator import (
    SQLSemanticValidator
)


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Fixed synthetic regression fixture; not a production business policy.
semantic_context = {'database': 'BPoR',
 'validation_rules': [{'rule_id': 'BPOR_001',
                       'description': 'required_column',
                       'validation_type': 'required_column',
                       'mandatory': True,
                       'applies_to': ['record_list'],
                       'column': 'trialIdentifyingNumber'},
                      {'rule_id': 'BPOR_002',
                       'description': 'required_order_by',
                       'validation_type': 'required_order_by',
                       'mandatory': True,
                       'applies_to': ['paginated_record_list'],
                       'column': 'idtrial'},
                      {'rule_id': 'BPOR_003',
                       'description': 'required_limit',
                       'validation_type': 'required_limit',
                       'mandatory': True,
                       'applies_to': ['paginated_record_list'],
                       'maximum': 25},
                      {'rule_id': 'BPOR_004',
                       'description': 'semantic',
                       'validation_type': 'semantic',
                       'mandatory': True,
                       'applies_to': ['clinical_discovery']},
                      {'rule_id': 'BPOR_005',
                       'description': 'count_query',
                       'validation_type': 'count_query',
                       'mandatory': True,
                       'applies_to': ['record_list_with_total']}]}


validator = SQLSemanticValidator(
    dialect="sqlite"
)


# =====================================================
# BASE SQL QUERIES
# =====================================================

BASE_SQL = """
SELECT
    idtrial,
    trialIdentifyingNumber,
    publicTitle,
    scientificTitle,
    condition
FROM studyBPoR
WHERE condition LIKE '%diabetes%'
ORDER BY idtrial
LIMIT 25;
"""


COUNT_SQL = """
SELECT COUNT(*) AS candidate_count
FROM studyBPoR
WHERE condition LIKE '%diabetes%';
"""


DIFFERENT_FILTER_COUNT_SQL = """
SELECT COUNT(*) AS candidate_count
FROM studyBPoR
WHERE condition LIKE '%cancer%';
"""


BASE_INTENTS = [
    "record_list",
    "paginated_record_list",
    "clinical_discovery",
    "record_list_with_total"
]


BASE_EXPECTED_STATUSES = {
    "BPOR_001": "PASS",
    "BPOR_002": "PASS",
    "BPOR_003": "PASS",
    "BPOR_004": "UNKNOWN",
    "BPOR_005": "FAIL"
}


# =====================================================
# EXECUTION HISTORY FIXTURES
# =====================================================

def create_execution(
    query,
    result="Test fixture: candidate records",
    sql_executed=True,
    result_complete=True
):
    """
    Create a simulated SQL execution record.

    These fixtures test validation behaviour without
    executing queries against the actual database.
    """

    return {
        "query": query,
        "result": result,
        "sql_executed": sql_executed,
        "result_complete": result_complete
    }


def create_expected_statuses(**overrides):
    """
    Return expected rule statuses with optional
    scenario-specific modifications.
    """

    expected = BASE_EXPECTED_STATUSES.copy()
    expected.update(overrides)

    return expected


# =====================================================
# REGRESSION TEST CASES
# =====================================================

TEST_CASES = [

    # -------------------------------------------------
    # T01: BASELINE
    # -------------------------------------------------

    {
        "test_id": "T01",
        "description": (
            "Baseline SQL without count query"
        ),
        "sql_query": BASE_SQL,
        "question_intents": BASE_INTENTS,
        "execution_history": [
            create_execution(BASE_SQL)
        ],
        "expected_statuses": (
            create_expected_statuses()
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T02: MISSING REQUIRED COLUMN
    # -------------------------------------------------

    {
        "test_id": "T02",
        "description": (
            "Missing external registry identifier"
        ),
        "sql_query": BASE_SQL.replace(
            "    trialIdentifyingNumber,\n",
            ""
        ),
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_001="FAIL"
            )
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T03: MISSING ORDER BY
    # -------------------------------------------------

    {
        "test_id": "T03",
        "description": (
            "Missing deterministic ordering"
        ),
        "sql_query": BASE_SQL.replace(
            "ORDER BY idtrial\n",
            ""
        ),
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_002="FAIL"
            )
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T04: MISSING LIMIT
    # -------------------------------------------------

    {
        "test_id": "T04",
        "description": (
            "Missing result-size restriction"
        ),
        "sql_query": BASE_SQL.replace(
            "LIMIT 25;",
            ";"
        ),
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_003="FAIL"
            )
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T05: LIMIT EXCEEDS MAXIMUM
    # -------------------------------------------------

    {
        "test_id": "T05",
        "description": (
            "LIMIT exceeds maximum permitted value"
        ),
        "sql_query": BASE_SQL.replace(
            "LIMIT 25",
            "LIMIT 100"
        ),
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_003="FAIL"
            )
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T06: VALID SMALLER LIMIT
    # -------------------------------------------------

    {
        "test_id": "T06",
        "description": (
            "Valid smaller page size"
        ),
        "sql_query": BASE_SQL.replace(
            "LIMIT 25",
            "LIMIT 10"
        ),
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_003="PASS"
            )
        ),
        "expected_compliance": "FAIL",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T07: SUCCESSFUL COUNT QUERY
    # -------------------------------------------------

    {
        "test_id": "T07",
        "description": (
            "Successful count query with matching filters"
        ),
        "sql_query": BASE_SQL,
        "question_intents": BASE_INTENTS,
        "execution_history": [
            create_execution(BASE_SQL),
            create_execution(
                query=COUNT_SQL,
                result="[(1771,)]"
            )
        ],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_005="PASS"
            )
        ),
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T08: COUNT QUERY WITH DIFFERENT FILTERS
    # -------------------------------------------------

    {
        "test_id": "T08",
        "description": (
            "Count query uses different filtering conditions"
        ),
        "sql_query": BASE_SQL,
        "question_intents": BASE_INTENTS,
        "execution_history": [
            create_execution(BASE_SQL),
            create_execution(
                query=DIFFERENT_FILTER_COUNT_SQL,
                result="[(500,)]"
            )
        ],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_005="UNKNOWN"
            )
        ),
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T09: FAILED COUNT QUERY
    # -------------------------------------------------

    {
        "test_id": "T09",
        "description": (
            "Count query was attempted but failed"
        ),
        "sql_query": BASE_SQL,
        "question_intents": BASE_INTENTS,
        "execution_history": [
            create_execution(BASE_SQL),
            create_execution(
                query=COUNT_SQL,
                result="Error: database execution failed",
                sql_executed=False,
                result_complete=False
            )
        ],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_005="UNKNOWN"
            )
        ),
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T10: COUNT RULE NOT APPLICABLE
    # -------------------------------------------------

    {
        "test_id": "T10",
        "description": (
            "Question does not require a total count"
        ),
        "sql_query": BASE_SQL,
        "question_intents": [
            "record_list",
            "paginated_record_list",
            "clinical_discovery"
        ],
        "execution_history": [
            create_execution(BASE_SQL)
        ],
        "expected_statuses": (
            create_expected_statuses(
                BPOR_005="NOT_APPLICABLE"
            )
        ),
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": True
    },

    # -------------------------------------------------
    # T11: INVALID SQL
    # -------------------------------------------------

    {
        "test_id": "T11",
        "description": (
            "Invalid SQL syntax"
        ),
        "sql_query": "SELECT (",
        "question_intents": BASE_INTENTS,
        "execution_history": [],
        "expected_statuses": {
            "BPOR_001": "UNKNOWN",
            "BPOR_002": "UNKNOWN",
            "BPOR_003": "UNKNOWN",
            "BPOR_004": "UNKNOWN",
            "BPOR_005": "UNKNOWN"
        },
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": False
    },

    # -------------------------------------------------
    # T12: MISSING QUESTION INTENTS
    # -------------------------------------------------

    {
        "test_id": "T12",
        "description": (
            "Question intents are unavailable"
        ),
        "sql_query": BASE_SQL,
        "question_intents": [],
        "execution_history": [
            create_execution(BASE_SQL)
        ],
        "expected_statuses": {
            "BPOR_001": "UNKNOWN",
            "BPOR_002": "UNKNOWN",
            "BPOR_003": "UNKNOWN",
            "BPOR_004": "UNKNOWN",
            "BPOR_005": "UNKNOWN"
        },
        "expected_compliance": "UNKNOWN",
        "expected_sql_parsed": True
    }
]


# =====================================================
# EXECUTE INDIVIDUAL TEST
# =====================================================

def run_test(test_case):

    print("\n" + "=" * 75)

    print(
        f"{test_case['test_id']}: "
        f"{test_case['description']}"
    )

    print("=" * 75)

    validation_result = validator.validate(
        sql_query=test_case["sql_query"],
        semantic_context=semantic_context,
        question_intents=test_case["question_intents"],
        execution_history=test_case["execution_history"],
        rule_context_complete=True
    )

    actual_checks = {
        check["rule_id"]: check
        for check in validation_result["all_rule_checks"]
    }

    expected_statuses = test_case["expected_statuses"]

    rule_results = []

    # -------------------------------------------------
    # Compare individual rule assessments
    # -------------------------------------------------

    for rule_id, expected_status in (
        expected_statuses.items()
    ):

        actual_check = actual_checks.get(
            rule_id,
            {}
        )

        actual_status = actual_check.get(
            "status",
            "MISSING"
        )

        correct = (
            actual_status == expected_status
        )

        rule_result = {
            "rule_id": rule_id,
            "expected_status": expected_status,
            "actual_status": actual_status,
            "correct": correct,
            "evidence": actual_check.get(
                "evidence",
                ""
            ),
            "validation_method": actual_check.get(
                "validation_method",
                ""
            )
        }

        rule_results.append(rule_result)

        print(f"\nRule ID: {rule_id}")

        print(
            "Expected status:",
            expected_status
        )

        print(
            "Actual status:",
            actual_status
        )

        print(
            "Assertion:",
            "PASS" if correct else "FAIL"
        )

        print(
            "Evidence:",
            rule_result["evidence"]
        )

        print("-" * 60)

    # -------------------------------------------------
    # Compare overall mandatory compliance
    # -------------------------------------------------

    actual_compliance = validation_result[
        "mandatory_rule_compliance"
    ]

    expected_compliance = test_case[
        "expected_compliance"
    ]

    compliance_correct = (
        actual_compliance == expected_compliance
    )

    # -------------------------------------------------
    # Compare SQL parsing status
    # -------------------------------------------------

    actual_sql_parsed = validation_result[
        "sql_parsed"
    ]

    expected_sql_parsed = test_case[
        "expected_sql_parsed"
    ]

    parsing_correct = (
        actual_sql_parsed == expected_sql_parsed
    )

    # -------------------------------------------------
    # Determine overall test result
    # -------------------------------------------------

    correct_rule_count = sum(
        result["correct"]
        for result in rule_results
    )

    total_rule_count = len(rule_results)

    test_passed = (
        correct_rule_count == total_rule_count
        and compliance_correct
        and parsing_correct
    )

    print("\n=== TEST SUMMARY ===")

    print(
        "Correct rule assessments:",
        f"{correct_rule_count}/{total_rule_count}"
    )

    print(
        "Expected mandatory compliance:",
        expected_compliance
    )

    print(
        "Actual mandatory compliance:",
        actual_compliance
    )

    print(
        "Compliance assertion:",
        "PASS" if compliance_correct else "FAIL"
    )

    print(
        "SQL parsing assertion:",
        "PASS" if parsing_correct else "FAIL"
    )

    print(
        "Overall test result:",
        "PASS" if test_passed else "FAIL"
    )

    return {
        "test_id": test_case["test_id"],
        "description": test_case["description"],
        "test_passed": test_passed,
        "rule_results": rule_results,
        "correct_rule_count": correct_rule_count,
        "total_rule_count": total_rule_count,
        "expected_compliance": expected_compliance,
        "actual_compliance": actual_compliance,
        "compliance_correct": compliance_correct,
        "expected_sql_parsed": expected_sql_parsed,
        "actual_sql_parsed": actual_sql_parsed,
        "parsing_correct": parsing_correct
    }


# =====================================================
# CONSOLIDATED EVALUATION REPORT
# =====================================================

def print_final_report(test_results):

    total_tests = len(test_results)

    passed_tests = sum(
        result["test_passed"]
        for result in test_results
    )

    failed_tests = total_tests - passed_tests

    total_rule_assessments = sum(
        result["total_rule_count"]
        for result in test_results
    )

    correct_rule_assessments = sum(
        result["correct_rule_count"]
        for result in test_results
    )

    correct_compliance_assessments = sum(
        result["compliance_correct"]
        for result in test_results
    )

    correct_parsing_assessments = sum(
        result["parsing_correct"]
        for result in test_results
    )

    rule_assessment_accuracy = (
        correct_rule_assessments
        / total_rule_assessments
        if total_rule_assessments
        else 0
    )

    compliance_accuracy = (
        correct_compliance_assessments
        / total_tests
        if total_tests
        else 0
    )

    parsing_accuracy = (
        correct_parsing_assessments
        / total_tests
        if total_tests
        else 0
    )

    test_pass_rate = (
        passed_tests / total_tests
        if total_tests
        else 0
    )

    # -------------------------------------------------
    # Expected and actual status distributions
    # -------------------------------------------------

    expected_distribution = Counter()
    actual_distribution = Counter()

    for test_result in test_results:

        for rule_result in test_result["rule_results"]:

            expected_distribution[
                rule_result["expected_status"]
            ] += 1

            actual_distribution[
                rule_result["actual_status"]
            ] += 1

    # -------------------------------------------------
    # Print individual test results
    # -------------------------------------------------

    print("\n" + "=" * 100)

    print("CONSOLIDATED REGRESSION TEST REPORT")

    print("=" * 100)

    print(
        f"{'Test':<8}"
        f"{'Description':<65}"
        f"{'Rules':<12}"
        f"{'Result':<10}"
    )

    print("-" * 100)

    for result in test_results:

        rule_summary = (
            f"{result['correct_rule_count']}/"
            f"{result['total_rule_count']}"
        )

        status = (
            "PASS"
            if result["test_passed"]
            else "FAIL"
        )

        print(
            f"{result['test_id']:<8}"
            f"{result['description']:<65}"
            f"{rule_summary:<12}"
            f"{status:<10}"
        )

    # -------------------------------------------------
    # Print evaluation metrics
    # -------------------------------------------------

    print("\n=== EVALUATION METRICS ===")

    print("Total test cases:", total_tests)
    print("Passed test cases:", passed_tests)
    print("Failed test cases:", failed_tests)

    print(
        "Test pass rate:",
        f"{test_pass_rate:.2%}"
    )

    print(
        "Total rule assessments:",
        total_rule_assessments
    )

    print(
        "Correct rule assessments:",
        correct_rule_assessments
    )

    print(
        "Rule assessment accuracy:",
        f"{rule_assessment_accuracy:.2%}"
    )

    print(
        "Mandatory compliance accuracy:",
        f"{compliance_accuracy:.2%}"
    )

    print(
        "SQL parsing accuracy:",
        f"{parsing_accuracy:.2%}"
    )

    # -------------------------------------------------
    # Print status distributions
    # -------------------------------------------------

    print("\n=== RULE STATUS DISTRIBUTION ===")

    print(
        f"{'Status':<20}"
        f"{'Expected':<15}"
        f"{'Actual':<15}"
    )

    for status in [
        "PASS",
        "FAIL",
        "UNKNOWN",
        "NOT_APPLICABLE",
        "MISSING"
    ]:

        print(
            f"{status:<20}"
            f"{expected_distribution[status]:<15}"
            f"{actual_distribution[status]:<15}"
        )

    # -------------------------------------------------
    # Identify failed tests
    # -------------------------------------------------

    if failed_tests:

        print("\n=== FAILED TESTS ===")

        for result in test_results:

            if not result["test_passed"]:

                print(
                    result["test_id"],
                    result["description"]
                )

    else:

        print(
            "\nAll regression tests passed."
        )

    return {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "test_pass_rate": test_pass_rate,
        "total_rule_assessments": (
            total_rule_assessments
        ),
        "correct_rule_assessments": (
            correct_rule_assessments
        ),
        "rule_assessment_accuracy": (
            rule_assessment_accuracy
        ),
        "mandatory_compliance_accuracy": (
            compliance_accuracy
        ),
        "sql_parsing_accuracy": (
            parsing_accuracy
        ),
        "expected_status_distribution": dict(
            expected_distribution
        ),
        "actual_status_distribution": dict(
            actual_distribution
        )
    }


# =====================================================
# SAVE EVALUATION RESULTS
# =====================================================

def save_results(test_results, summary):

    output_directory = (
        PROJECT_ROOT
        / "evaluation"
        / "sql_semantic_validator"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory
        / "regression_test_results_fixed_fixture.json"
    )

    report = {
        "database": "BPoR",
        "validator": "SQLSemanticValidator",
        "evaluation_type": "deterministic_regression",
        "semantic_context_source": "fixed_synthetic_fixture",
        "summary": summary,
        "test_results": test_results
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        "\nEvaluation results saved to:"
    )

    print(output_path)


# =====================================================
# MAIN EXECUTION
# =====================================================

def main():

    test_results = []

    for test_case in TEST_CASES:

        result = run_test(test_case)

        test_results.append(result)

    summary = print_final_report(
        test_results
    )

    save_results(
        test_results,
        summary
    )

    # Raise an error only after all test cases
    # have been evaluated and results saved.

    assert summary["failed_tests"] == 0, (
        f"{summary['failed_tests']} regression "
        "test(s) failed."
    )


if __name__ == "__main__":

    main()
