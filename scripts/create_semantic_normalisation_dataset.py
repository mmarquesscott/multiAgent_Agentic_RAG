
import json
from pathlib import Path
from collections import Counter


questions = []


def add(
    question_id,
    category,
    question,
    expected_concepts=None,
    replacements=None,
    ambiguous_candidates=None,
    protected_entities=None,
    forbidden_concepts=None
):

    expanded_query = question

    for original, canonical in replacements or []:
        expanded_query = expanded_query.replace(
            original,
            f"{original} ({canonical})",
            1
        )

    questions.append({
        "question_id": question_id,
        "category": category,
        "question": question,
        "expected_canonical_concepts": expected_concepts or [],
        "expected_expanded_query": expanded_query,
        "expected_ambiguous_candidates": ambiguous_candidates or [],
        "protected_entities": protected_entities or [],
        "forbidden_canonical_concepts": forbidden_concepts or [],
        "expected_query_change": expanded_query != question
    })


# =====================================================
# 1. ACRONYM EXPANSION
# =====================================================

add(
    "SN001", "acronym_expansion",
    "What does the HRA do?",
    ["Health Research Authority"],
    [("HRA", "Health Research Authority")]
)

add(
    "SN002", "acronym_expansion",
    "How does NCVR work?",
    ["National Contract Value Review"],
    [("NCVR", "National Contract Value Review")]
)

add(
    "SN003", "acronym_expansion",
    "What training is required for GCP?",
    ["Good Clinical Practice"],
    [("GCP", "Good Clinical Practice")]
)

add(
    "SN004", "acronym_expansion",
    "How can I find research through BPoR?",
    ["Be Part of Research"],
    [("BPoR", "Be Part of Research")]
)

add(
    "SN005", "acronym_expansion",
    "Can people with COPD participate in research?",
    ["Chronic obstructive pulmonary disease"],
    [("COPD", "Chronic obstructive pulmonary disease")]
)


# =====================================================
# 2. LINGUISTIC VARIANTS
# =====================================================

add(
    "SN006", "linguistic_variants",
    "How do I write a plain English summary?",
    ["lay summary"],
    [("plain English summary", "lay summary")]
)

add(
    "SN007", "linguistic_variants",
    "What support is available for a commercial trial?",
    ["commercial study"],
    [("commercial trial", "commercial study")]
)

add(
    "SN008", "linguistic_variants",
    "What support can I get when setting up a study?",
    ["study setup"],
    [("setting up a study", "study setup")]
)

add(
    "SN009", "linguistic_variants",
    "Can healthy volunteers participate in research?",
    ["healthy volunteer"],
    [("healthy volunteers", "healthy volunteer")]
)

add(
    "SN010", "linguistic_variants",
    "What support can I get for interventional research?",
    ["interventional study"],
    [("interventional research", "interventional study")]
)


# =====================================================
# 3. AMBIGUOUS TERMINOLOGY
# =====================================================

add(
    "SN011", "ambiguous_terminology",
    "What support can I get for API?",
    ambiguous_candidates=[
        "Associate Principal Investigator",
        "Application Programming Interface"
    ]
)

add(
    "SN012", "ambiguous_terminology",
    "What are the responsibilities of a CI?",
    ambiguous_candidates=[
        "Continuous Improvement",
        "Chief Investigator"
    ]
)

add(
    "SN013", "ambiguous_terminology",
    "Who approves a PO?",
    ambiguous_candidates=[
        "Purchase Order",
        "Product Owner"
    ]
)

add(
    "SN014", "ambiguous_terminology",
    "What does recruitment count mean?",
    ambiguous_candidates=[
        "participant recruitment"
    ]
)

add(
    "SN015", "ambiguous_terminology",
    "What research opportunities are available for people with MS?",
    ambiguous_candidates=[
        "Multiple sclerosis"
    ]
)


# =====================================================
# 4. PROTECTED NAMED ENTITIES
# =====================================================

add(
    "SN016", "protected_entities",
    "What research support can I get at Guy's and St Thomas' NHS Foundation Trust?",
    expected_concepts=[
        "Guy's and St Thomas' NHS Foundation Trust"
    ],
    protected_entities=[
        "Guy's and St Thomas' NHS Foundation Trust"
    ]
)

add(
    "SN017", "protected_entities",
    "What research support can I get at Leeds Teaching Hospitals NHS Trust?",
    protected_entities=[
        "Leeds Teaching Hospitals NHS Trust"
    ]
)

add(
    "SN018", "protected_entities",
    "What research support does NHS England provide?",
    protected_entities=["NHS England"]
)

add(
    "SN019", "protected_entities",
    'Find information about the study "COPD Research Programme".',
    protected_entities=[
        "COPD Research Programme"
    ]
)

add(
    "SN020", "protected_entities",
    'Find information about "commercial research" and GCP.',
    expected_concepts=["Good Clinical Practice"],
    replacements=[
        ("GCP", "Good Clinical Practice")
    ],
    protected_entities=[
        "commercial research"
    ]
)


# =====================================================
# 5. OVERLAPPING TERMINOLOGY
# =====================================================

add(
    "SN021", "overlapping_terminology",
    "What support can I get for non-commercial research?",
    ["non-commercial study"],
    [("non-commercial research", "non-commercial study")],
    forbidden_concepts=["commercial study"]
)

add(
    "SN022", "overlapping_terminology",
    "What guidance can I get for ETC PPV?",
    ["Excess Treatment Cost Per Participant Value"],
    [("ETC PPV", "Excess Treatment Cost Per Participant Value")],
    forbidden_concepts=["Excess Treatment Costs"]
)

add(
    "SN023", "overlapping_terminology",
    "What support can I get from the Regional RDN?",
    ["Regional Research Delivery Network"],
    [("Regional RDN", "Regional Research Delivery Network")],
    forbidden_concepts=["Research Delivery Network"]
)

add(
    "SN024", "overlapping_terminology",
    "What guidance can I get for LPMS SoC?",
    ["LPMS Systems of Choice"],
    [("LPMS SoC", "LPMS Systems of Choice")],
    forbidden_concepts=["Local Portfolio Management System"]
)

add(
    "SN025", "overlapping_terminology",
    "What guidance can I get for commercial collaborative research?",
    ["commercial collaborative study"],
    [(
        "commercial collaborative research",
        "commercial collaborative study"
    )]
)


# =====================================================
# 6. CONTROL QUESTIONS
# =====================================================

add(
    "SN026", "control",
    "How can I take part in research?"
)

add(
    "SN027", "control",
    "Where can I find funding opportunities?"
)

add(
    "SN028", "control",
    "Can I withdraw after giving consent?"
)

add(
    "SN029", "control",
    "Who can help me find suitable studies?"
)

add(
    "SN030", "control",
    "How do researchers protect personal information?"
)


# =====================================================
# DATASET VALIDATION AND EXPORT
# =====================================================

assert len(questions) == 30

question_ids = [
    item["question_id"] for item in questions
]

assert len(set(question_ids)) == 30

category_counts = Counter(
    item["category"] for item in questions
)

assert len(category_counts) == 6
assert all(count == 5 for count in category_counts.values())

output_path = Path(
    "data/evaluation/semantic_normalisation_questions.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_path.write_text(
    json.dumps(
        questions,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("=== SEMANTIC NORMALISATION DATASET ===")
print(f"Total questions: {len(questions)}")
print(f"Unique question IDs: {len(set(question_ids))}")

print("\nQuestions by category:")

for category, count in category_counts.items():
    print(f"{category}: {count}")

print("\nDataset validation: PASSED")
print(f"Dataset saved to: {output_path}")
