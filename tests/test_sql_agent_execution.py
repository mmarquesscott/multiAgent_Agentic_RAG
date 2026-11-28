from src.agents.sql_agent import SQLAgent


def test_database(database_name, question):

    print(f"\n=== TESTING {database_name} ===")

    agent = SQLAgent(
        database_name=database_name
    )

    result = agent.answer(question)

    print("\n=== TEST RESULTS ===")

    print("Database:", result["database"])
    print("Answer:", result["answer"])
    print("SQL attempted:", result["sql_attempted"])
    print("SQL executed:", result["sql_executed"])
    print("Attempts:", result["attempts"])
    print("Execution time:", result["execution_time"])

    assert result["attempts"] <= 2

    if result["sql_executed"]:
        assert result["sql_attempted"]


if __name__ == "__main__":

    test_database(
        "CPMS_RAG",
        "How many unique studies are recorded "
        "in the database?"
    )

    test_database(
        "BPoR",
        "How many studies are recorded "
        "in the database?"
    )