import json

from pathlib import Path

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)

from src.utils.semantic_context_selector import (
    SemanticContextSelector
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


EXPECTED_COLUMNS = {
    "idtrial",
    "trialidentifyingnumber",
    "condition",
    "category",
    "publictitle",
    "scientifictitle",
}


def get_selected_columns(context):

    return {
        column["name"].casefold()
        for table in context.get("tables", [])
        if table["table"].casefold() == "studybpor"
        for column in table.get("columns", [])
    }


def main():

    semantic_layer_path = (
        PROJECT_ROOT
        / "data"
        / "semantic_layers"
        / "bpor_semantic_layer.json"
    )

    selector = SemanticContextSelector(
        semantic_layer_path
    )

    expander = SemanticQueryExpander(
        terminology=[]
    )

    test_cases = [
        {
            "id": "T01",
            "question": (
                "What studies investigate "
                "diabetic retinopathy?"
            ),
            "negated": False,
            "protected": False,
            "allow_expansion": True,
        },
        {
            "id": "T02",
            "question": (
                "What studies investigate diabetes?"
            ),
            "negated": False,
            "protected": False,
            "allow_expansion": True,
        },
        {
            "id": "T03",
            "question": (
                "What studies investigate "
                "non-diabetic neuropathy?"
            ),
            "negated": True,
            "protected": False,
            "allow_expansion": False,
        },
        {
            "id": "T04",
            "question": (
                "What studies investigate breast cancer?"
            ),
            "negated": False,
            "protected": False,
            "allow_expansion": True,
        },
        {
            "id": "T05",
            "question": (
                'Find the study "Diabetic Retinopathy"'
            ),
            "negated": False,
            "protected": True,
            "allow_expansion": False,
        },
        {
            "id": "T06",
            "question": (
                "What studies recruit people "
                "without diabetes?"
            ),
            "negated": True,
            "protected": False,
            "allow_expansion": False,
        },
    ]

    passed = 0

    print("\n=== BPOR SEMANTIC CONTEXT TESTS ===")

    for case in test_cases:

        question = case["question"]

        normalisation = expander.expand(question)

        matches = normalisation[
            "bpor_terminology_matches"
        ]

        print("\n=== NORMALISATION DEBUG ===")
        print("Question:", question)
        print("Number of matches:", len(matches))
        print(json.dumps(matches, indent=2))

        context = json.loads(
            selector.get_context(
                question=question,
                sql_query="",
                canonical_concepts=normalisation[
                    "canonical_concepts"
                ],
                bpor_terminology_matches=matches,
            )
        )

        selected_columns = get_selected_columns(
            context
        )

        print(f"\n{case['id']}: {question}")

        print("Selected tables:", [
            table["table"]
            for table in context.get("tables", [])
        ])

        print(
            "Selected columns:",
            sorted(selected_columns)
        )

        context_matches = context.get(
            "bpor_terminology_matches", []
        )

        print("Terminology matches:")

        print(json.dumps(
            context_matches,
            indent=2,
            ensure_ascii=False
        ))

        assert context_matches

        assert context_matches == matches

        for match in context_matches:

            assert (
                match["negated"]
                == case["negated"]
            )

            assert (
                match["protected"]
                == case["protected"]
            )

            assert (
                match["allow_category_expansion"]
                == case["allow_expansion"]
            )

        if not case["protected"]:

            assert EXPECTED_COLUMNS.issubset(
                selected_columns
            ), (
                "Missing terminology columns: "
                f"{EXPECTED_COLUMNS - selected_columns}"
            )

        else:

            assert not selector._required_terminology_columns(
                "studyBPoR",
                context_matches
            )

        assert context.get(
            "terminology_interpretation_rules"
        )

        passed += 1

        print(f"{case['id']}: PASS")

    # ---------------------------------------------------------
    # T07: Verify multiple category relationships
    # ---------------------------------------------------------

    question = "What studies investigate delirium?"

    normalisation = expander.expand(question)

    context = json.loads(
        selector.get_context(
            question=question,
            bpor_terminology_matches=normalisation[
                "bpor_terminology_matches"
            ],
        )
    )

    delirium = next(
        match
        for match in context["bpor_terminology_matches"]
        if match["matched_term"] == "delirium"
        and match["semantic_type"] == "clinical_condition"
    )

    assert len(
        delirium["associated_categories"]
    ) == 4

    passed += 1

    print("\nT07: Multiple categories preserved - PASS")

    # ---------------------------------------------------------
    # T08: Verify ablation configuration
    # ---------------------------------------------------------

    question = (
        "What studies investigate diabetic retinopathy?"
    )

    baseline_context = json.loads(
        selector.get_context(
            question=question
        )
    )

    assert not baseline_context.get(
        "bpor_terminology_matches"
    )

    assert not baseline_context.get(
        "terminology_interpretation_rules"
    )

    passed += 1

    print("\nT08: Ablation configuration - PASS")

    # ---------------------------------------------------------
    # T09: Verify CPMS isolation
    # ---------------------------------------------------------

    cpms_selector = SemanticContextSelector(
        PROJECT_ROOT
        / "data"
        / "semantic_layers"
        / "cpms_semantic_layer.json"
    )

    normalisation = expander.expand(question)

    cpms_baseline = json.loads(
        cpms_selector.get_context(
            question=question
        )
    )

    cpms_enhanced = json.loads(
        cpms_selector.get_context(
            question=question,
            bpor_terminology_matches=normalisation[
                "bpor_terminology_matches"
            ],
        )
    )

    assert cpms_baseline == cpms_enhanced

    passed += 1

    print("\nT09: CPMS isolation - PASS")

    # ---------------------------------------------------------
    # Test summary
    # ---------------------------------------------------------

    print("\n=== TEST SUMMARY ===")
    print(f"Passed: {passed}/9")


if __name__ == "__main__":
    main()