import json

from src.terminology.bpor_terminology import BPoRTerminology


def main():

    terminology = BPoRTerminology()

    questions = [
        "What studies in BPoR investigate diabetes?",
        "What studies investigate diabetic retinopathy?",
        "What studies investigate diabetic foot ulcers?",
        "Are there studies investigating insulin resistance?",
        "What studies investigate hyperglycaemia?",
        "What studies investigate breast cancer?",
        "What studies investigate Parkinson's disease?",
        "What studies investigate non-diabetic neuropathy?",
        "What studies investigate CATEGORISER_BLANK?"
    ]

    print("\n=== BPOR TERMINOLOGY TEST ===")

    for index, question in enumerate(questions, start=1):

        print(f"\nTEST {index}")
        print(f"Question: {question}")

        results = terminology.identify_terms(question)

        print(json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ))

    print("\n=== MULTIPLE CATEGORY CONDITIONS ===")

    multiple_categories = {
        condition: categories
        for condition, categories
        in terminology.condition_index.items()
        if len(categories) > 1
    }

    print(
        f"Conditions with multiple categories: "
        f"{len(multiple_categories)}"
    )

    for condition, categories in sorted(
        multiple_categories.items()
    ):

        print(f"\nCondition: {condition}")

        print(json.dumps(
            categories,
            indent=2,
            ensure_ascii=False
        ))

    # Structural regression checks

    assert len(terminology.category_index) == 34
    assert len(terminology.condition_index) == 17965
    assert len(multiple_categories) == 40

    assert sum(
        len(categories)
        for categories
        in terminology.condition_index.values()
    ) == 18011

    assert terminology.lookup_category(
        "CATEGORISER_BLANK"
    ) is None

    assert terminology.lookup_condition(
        "Diabetic Retinopathy"
    ) == terminology.lookup_condition(
        "diabetic retinopathy"
    )

    print("\nAll structural assertions passed.")


if __name__ == "__main__":
    main()