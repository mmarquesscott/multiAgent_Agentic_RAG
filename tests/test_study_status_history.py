from src.agents.sql_agent import SQLAgent


agent = SQLAgent(database_name="CPMS_RAG")

test_questions = [
    {
        "id": "H01",
        "question": "How many historical study status records are available in CPMS?",
        "expected": 121994
    },
    {
        "id": "H02",
        "question": (
            "How many unique studies have historical "
            "status records?"
        ),
        "expected": 45681
    },
    {
        "id": "H03",
        "question": (
            "How many unique studies have had "
            "each historical study status?"
        ),
        "expected": {
            "Open, With Recruitment": 23580,
            "In Setup, Approval Received": 22368,
            "Open to Recruitment": 21679,
            "Closed to Recruitment, In Follow Up": 17488,
            "Closed to Recruitment, No Follow Up": 8724,
            "Closed to Recruitment, Follow Up Complete": 7344,
            "In Setup, Pending Approval": 6220,
            "Suspended": 3317,
            "Withdrawn During Setup": 2712,
            "Pre-Setup": 1818,
            "In Setup, Pending NHS Permission": 1183,
            "In Setup, NHS Permission Received": 1120,
            "Withdrawn in Pre-Setup": 597,
            "In Setup": 583
        }
    }
]

for test in test_questions:

    print("\n" + "=" * 60)
    print("TEST:", test["id"])
    print("Question:", test["question"])
    print("Expected answer:", test["expected"])

    result = agent.answer(test["question"])

    print("\n=== TEST RESULTS ===")
    print("Answer:", result["answer"])
    print("SQL attempted:", result["sql_attempted"])
    print("SQL executed:", result["sql_executed"])
    print("Attempts:", result["attempts"])
    print("Execution time:", result["execution_time"])

    if not result["sql_executed"]:
        print(
            f"TEST FAILED: {test['id']} "
            "- SQL execution unsuccessful."
        )
    else:
        print(
            f"SQL EXECUTION PASSED: {test['id']}"
        )