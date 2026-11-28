from src.agents.supervisor_graph import MultiAgentRAGGraph


def main():

    question = (
        "What studies in BPoR investigate "
        "diabetic retinopathy?"
    )

    sql_query = """
        SELECT
            idtrial,
            trialIdentifyingNumber,
            publicTitle,
            scientificTitle,
            condition,
            category
        FROM studyBPoR
        WHERE condition LIKE '%diabetic retinopathy%'
        LIMIT 25
    """

    terminology_matches = [
        {
            "matched_term": "diabetic retinopathy",
            "semantic_type": "clinical_condition",
            "source": "BPoR",
            "protected": False,
            "negated": False,
        }
    ]

    intents = (
        MultiAgentRAGGraph._identify_bpor_question_intents(
            question=question,
            sql_query=sql_query,
            terminology_matches=terminology_matches,
        )
    )

    expected_intents = {
        "record_list",
        "paginated_record_list",
        "clinical_discovery",
    }

    print("\n=== BPOR QUESTION INTENT TEST ===")

    print("Question:", question)
    print("Expected intents:", sorted(expected_intents))
    print("Actual intents:", intents)

    assert set(intents) == expected_intents, (
        f"Expected {expected_intents}, "
        f"but received {intents}"
    )

    print(
        "\nT01: BPoR question intent classification - PASS"
    )

    print("\n=== TEST SUMMARY ===")
    print("Passed: 1/1")


if __name__ == "__main__":
    main()