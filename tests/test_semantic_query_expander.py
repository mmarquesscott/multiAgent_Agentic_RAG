from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)


def test_semantic_query_expander():

    terminology = [
        {
            "canonical_term": "National Health Service",
            "acronyms": ["NHS"],
            "variants": [],
            "domain": "uk_research_system",
            "ambiguous": False,
        },
        {
            "canonical_term": "study setup completion",
            "acronyms": [],
            "variants": [
                "complete setup",
                "completed setup",
            ],
            "domain": "research_delivery",
            "ambiguous": False,
        },
        {
            "canonical_term": "participant recruitment",
            "acronyms": [],
            "variants": [
                "participants recruited",
                "participants were recruited",
            ],
            "domain": "research_delivery",
            "ambiguous": False,
        },
    ]

    normalizer = SemanticQueryExpander(
        terminology=terminology
    )

    tests = [
        {
            "id": "N01",
            "question": "What is NHS?",
            "expected": (
                "What is NHS (National Health Service)?"
            ),
        },
        {
            "id": "N02",
            "question": (
                "How many studies are from "
                "MANCHESTER UNIVERSITY NHS FOUNDATION TRUST?"
            ),
            "expected": (
                "How many studies are from "
                "MANCHESTER UNIVERSITY NHS FOUNDATION TRUST?"
            ),
        },
        {
            "id": "N03",
            "question": (
                "How many studies are from "
                "Leeds Teaching Hospitals NHS Trust?"
            ),
            "expected": (
                "How many studies are from "
                "Leeds Teaching Hospitals NHS Trust?"
            ),
        },
        {
            "id": "N04",
            "question": (
                "How many studies completed setup?"
            ),
            "expected": (
                "How many studies completed setup "
                "(study setup completion)?"
            ),
        },
        {
            "id": "N05",
            "question": (
                "How many participants were recruited "
                "for study 59280?"
            ),
            "expected": (
                "How many participants were recruited "
                "(participant recruitment) for study 59280?"
            ),
        },
        {
            "id": "N06",
            "question": (
                "How long did it take studies from "
                "MANCHESTER UNIVERSITY NHS FOUNDATION TRUST "
                "to complete setup?"
            ),
            "expected": (
                "How long did it take studies from "
                "MANCHESTER UNIVERSITY NHS FOUNDATION TRUST "
                "to complete setup (study setup completion)?"
            ),
        },
        {
            "id": "N07",
            "question": (
                'Find the study titled "NHS Research Study".'
            ),
            "expected": (
                'Find the study titled "NHS Research Study".'
            ),
        },
        {
            "id": "N08",
            "question": (
                "What does NHS mean in "
                "Leeds Teaching Hospitals NHS Trust?"
            ),
            "expected": (
                "What does NHS (National Health Service) "
                "mean in Leeds Teaching Hospitals NHS Trust?"
            ),
        },
    ]

    passed = 0

    for test in tests:

        result = normalizer.expand(test["question"])

        actual = result["expanded_query"]

        success = actual == test["expected"]

        passed += int(success)

        print("\n" + "=" * 60)

        print("Test:", test["id"])
        print("Original:", test["question"])
        print("Expected:", test["expected"])
        print("Actual:", actual)

        print(
            "Canonical concepts:",
            result["canonical_concepts"]
        )

        print(
            "Protected entities:",
            result["protected_entities"]
        )

        print(
            "Result:",
            "PASS" if success else "FAIL"
        )

    print("\n=== NORMALISATION EVALUATION ===")

    print("Total tests:", len(tests))
    print("Passed:", passed)
    print("Failed:", len(tests) - passed)

    print(f"Accuracy: {passed / len(tests):.2%}")

    assert passed == len(tests)


if __name__ == "__main__":

    test_semantic_query_expander()