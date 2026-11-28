
from types import SimpleNamespace

from src.agents.sql_agent import SQLAgent


TEST_CASES = [

    {
        "test_id": "E01",
        "description": "Successful SQL result",
        "observation": "[(1, 'Study A')]",
        "expected": (True, True, False)
    },

    {
        "test_id": "E02",
        "description": "Valid empty SQL result",
        "observation": "[]",
        "expected": (True, True, False)
    },

    {
        "test_id": "E03",
        "description": "Successful count query",
        "observation": "[(1771,)]",
        "expected": (True, True, False)
    },

    {
        "test_id": "E04",
        "description": "Truncated SQL result",
        "observation": (
            "[(1, 'Study A')"
            "\n[RESULT TRUNCATED: Reduce page size.]"
        ),
        "expected": (True, False, True)
    },

    {
        "test_id": "E05",
        "description": "Missing database table",
        "observation": (
            "Error: (sqlite3.OperationalError) "
            "no such table: Study"
        ),
        "expected": (False, False, False)
    },

    {
        "test_id": "E06",
        "description": "Invalid SQL syntax",
        "observation": (
            "Error: near SELECT: syntax error"
        ),
        "expected": (False, False, False)
    },

    {
        "test_id": "E07",
        "description": "Missing observation",
        "observation": None,
        "expected": (False, False, False)
    },

    {
        "test_id": "E08",
        "description": "Unavailable observation",
        "observation": "",
        "expected": (False, False, False)
    },

    {
        "test_id": "E09",
        "description": (
            "Error-related words within valid data"
        ),
        "observation": (
            "[(1, 'Database syntax error research')]"
        ),
        "expected": (True, True, False)
    },

    {
        "test_id": "E10",
        "description": "Zero matching records",
        "observation": "[(0,)]",
        "expected": (True, True, False)
    }
]


def main():

    passed = 0
    total = 0

    print(
        "\n=== SQL EXECUTION HISTORY REGRESSION ==="
    )

    for test in TEST_CASES:

        result = SQLAgent.classify_sql_result(
            test["observation"]
        )

        actual = (
            result["sql_executed"],
            result["result_complete"],
            result["result_truncated"]
        )

        correct = actual == test["expected"]

        passed += int(correct)
        total += 1

        print(
            f"\n{test['test_id']}: "
            f"{test['description']}"
        )

        print("Expected:", test["expected"])
        print("Actual:", actual)

        print(
            "Result:",
            "PASS" if correct else "FAIL"
        )

    # Test SQL extraction from dictionary input.

    query = "SELECT COUNT(*) FROM studyBPoR;"

    extracted = SQLAgent.extract_sql_query({
        "query": query
    })

    correct = extracted == query

    passed += int(correct)
    total += 1

    print("\nE11: Dictionary SQL extraction")
    print("Result:", "PASS" if correct else "FAIL")

    # Test SQL extraction from string input.

    extracted = SQLAgent.extract_sql_query(query)

    correct = extracted == query

    passed += int(correct)
    total += 1

    print("\nE12: String SQL extraction")
    print("Result:", "PASS" if correct else "FAIL")

    # Test structured execution history without
    # initialising the database or LLM.

    agent = SQLAgent.__new__(SQLAgent)

    agent.database_name = "BPoR"

    query_steps = [
        (
            SimpleNamespace(
                tool="sql_db_query",
                tool_input={"query": query}
            ),
            "[(1771,)]"
        ),
        (
            SimpleNamespace(
                tool="sql_db_query",
                tool_input="SELECT * FROM studyBPoR;"
            ),
            "[RESULT TRUNCATED: Reduce page size.]"
        )
    ]

    history = agent.build_execution_history(
        query_steps=query_steps,
        attempt=2,
        starting_query_id=3
    )

    correct = (
        len(history) == 2
        and history[0]["query_id"] == 3
        and history[1]["query_id"] == 4
        and history[0]["attempt"] == 2
        and history[1]["attempt"] == 2
        and history[0]["database"] == "BPoR"
        and history[0]["query"] == query
        and history[0]["sql_executed"] is True
        and history[0]["result_complete"] is True
        and history[1]["sql_executed"] is True
        and history[1]["result_complete"] is False
        and history[1]["result_truncated"] is True
    )

    passed += int(correct)
    total += 1

    print("\nE13: Structured execution history")
    print("Result:", "PASS" if correct else "FAIL")

    print("\n=== CONSOLIDATED TEST RESULTS ===")

    print("Total tests:", total)
    print("Passed:", passed)
    print("Failed:", total - passed)

    print(
        "Test pass rate:",
        f"{passed / total:.2%}"
    )

    assert passed == total, (
        "SQL execution history regression failed."
    )

    print("\nAll regression tests passed.")


if __name__ == "__main__":
    main()
