import json

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)


def main():

    # Minimal curated terminology fixture
    terminology = [
        {
            "canonical_term": "Be Part of Research",
            "acronyms": ["BPoR"],
            "variants": [],
            "domain": "research_delivery",
            "source": "NIHR terminology",
            "ambiguous": False
        }
    ]

    expander = SemanticQueryExpander(
        terminology=terminology
    )

    test_cases = [
        {
            "id": "T01",
            "question": (
                "What studies in BPoR investigate "
                "diabetic retinopathy?"
            ),
            "term": "diabetic retinopathy",
            "negated": False,
            "protected": False,
            "allow_expansion": True
        },
        {
            "id": "T02",
            "question": (
                "What studies investigate "
                "non-diabetic neuropathy?"
            ),
            "term": "diabetic neuropathy",
            "negated": True,
            "protected": False,
            "allow_expansion": False
        },
        {
            "id": "T03",
            "question": (
                'Find the study "Diabetic Retinopathy"'
            ),
            "term": "diabetic retinopathy",
            "negated": False,
            "protected": True,
            "allow_expansion": False
        },
        {
            "id": "T04",
            "question": (
                "What studies investigate breast cancer?"
            ),
            "term": "breast cancer",
            "negated": False,
            "protected": False,
            "allow_expansion": True
        },
        {
            "id": "T05",
            "question": (
                "What studies recruit people "
                "without diabetes?"
            ),
            "term": "diabetes",
            "negated": True,
            "protected": False,
            "allow_expansion": False
        }
    ]

    passed = 0

    print("\n=== BPOR SEMANTIC INTEGRATION TESTS ===")

    for case in test_cases:

        result = expander.expand(case["question"])

        matches = result["bpor_terminology_matches"]

        print(f"\n{case['id']}: {case['question']}")

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ))

        target_matches = [
            match
            for match in matches
            if match["matched_term"] == case["term"]
        ]

        assert target_matches, (
            f"{case['id']}: Expected term not recognised"
        )

        for match in target_matches:

            assert match["negated"] == case["negated"]

            assert match["protected"] == case["protected"]

            assert (
                match["allow_category_expansion"]
                == case["allow_expansion"]
            )

            assert match["requires_contextual_validation"]

            assert not match["clinical_condition_verified"]

        assert (
            result["original_query"] == case["question"]
        )

        passed += 1

        print(f"{case['id']}: PASS")

    # Verify existing terminology functionality

    result = expander.expand(
        "What studies in BPoR investigate diabetes?"
    )

    assert (
        "Be Part of Research"
        in result["canonical_concepts"]
    )

    assert (
        "BPoR (Be Part of Research)"
        in result["expanded_query"]
    )

    print("\nT06: Existing terminology preserved - PASS")

    passed += 1

    # Verify ablation configuration

    baseline_expander = SemanticQueryExpander(
        terminology=terminology,
        enable_bpor_terminology=False
    )

    question = (
        "What studies in BPoR investigate diabetes?"
    )

    baseline = baseline_expander.expand(question)
    enhanced = expander.expand(question)

    assert baseline["bpor_terminology_matches"] == []

    assert enhanced["bpor_terminology_matches"]

    for key in baseline:

        if key != "bpor_terminology_matches":

            assert baseline[key] == enhanced[key]

    print("\nT07: Ablation configuration - PASS")

    passed += 1

    print("\n=== TEST SUMMARY ===")
    print(f"Passed: {passed}/7")


if __name__ == "__main__":
    main()