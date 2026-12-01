

import json
import math
from pathlib import Path

import pandas as pd

DATA = Path("data")

# Evaluation parameters
TOP_K = 3
EXPECTED_QUESTIONS = 59
EXPECTED_CONFIGURATIONS = 11

STRICT_THRESHOLD = 2
INCLUSIVE_THRESHOLD = 1


# ==========================================
# 1. LOAD EVALUATION DATA
# ==========================================

with open(
    DATA / "fusion_results.json",
    encoding="utf-8"
) as f:
    fusion_results = json.load(f)

with open(
    DATA / "llm_relevance_judgments.json",
    encoding="utf-8"
) as f:
    judgments = json.load(f)

with open(
    DATA / "evaluation_questions.json",
    encoding="utf-8"
) as f:
    evaluation_questions = json.load(f)

if isinstance(evaluation_questions, dict):
    evaluation_questions = evaluation_questions["questions"]


# ==========================================
# 2. BUILD RELEVANCE LOOKUP
# ==========================================

relevance_lookup = {}

for judgment in judgments.values():

    key = (
        judgment["question_id"],
        str(judgment["chunk_id"])
    )

    relevance = judgment["relevance"]

    if type(relevance) is not int or relevance not in (0, 1, 2):
        raise ValueError(
            f"Invalid relevance score for {key}: {relevance}"
        )

    if key in relevance_lookup:
        if relevance_lookup[key] != relevance:
            raise ValueError(
                f"Conflicting relevance judgements for {key}"
            )

    relevance_lookup[key] = relevance


# ==========================================
# 3. EVALUATION METRIC FUNCTIONS
# ==========================================

def precision_at_k(scores, threshold):

    return sum(
        score >= threshold
        for score in scores
    ) / TOP_K


def dcg(scores):

    return sum(
        (2**score - 1) / math.log2(rank + 2)
        for rank, score in enumerate(scores)
    )


def reciprocal_rank(scores, threshold):

    for rank, score in enumerate(scores, start=1):

        if score >= threshold:
            return 1.0 / rank

    return 0.0


# ==========================================
# 4. VALIDATE EXPERIMENT CONFIGURATIONS
# ==========================================

expected_questions = {
    item["question_id"]
    for item in evaluation_questions
}

if (
    len(expected_questions) != EXPECTED_QUESTIONS
    or len(evaluation_questions) != EXPECTED_QUESTIONS
):
    raise ValueError(
        "Incorrect evaluation question count "
        "or duplicate question IDs"
    )

if len(fusion_results) != EXPECTED_CONFIGURATIONS:
    raise ValueError(
        "Incorrect number of fusion configurations"
    )

expected_weights = {
    (round(i / 10, 1), round(1 - i / 10, 1))
    for i in range(11)
}

actual_weights = {
    (config["alpha"], config["beta"])
    for config in fusion_results
}

if actual_weights != expected_weights:
    raise ValueError(
        "Missing or incorrect fusion weight combinations"
    )

for configuration in fusion_results:

    question_ids = [
        result["question_id"]
        for result in configuration["questions"]
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(
            f"Duplicate questions for "
            f"alpha={configuration['alpha']}"
        )

    if set(question_ids) != expected_questions:
        raise ValueError(
            f"Incorrect question set for "
            f"alpha={configuration['alpha']}"
        )


# ==========================================
# 5. BUILD CURRENT TOP-3 EVALUATION POOL
# ==========================================

required_pairs = set()

for configuration in fusion_results:

    for result in configuration["questions"]:

        question_id = result["question_id"]
        top_candidates = result["top_candidates"][:TOP_K]

        if len(top_candidates) != TOP_K:
            raise ValueError(
                f"{question_id}: Incorrect top-k count"
            )

        chunk_ids = [
            str(candidate["chunk_id"])
            for candidate in top_candidates
        ]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                f"{question_id}: Duplicate top-k candidates"
            )

        for chunk_id in chunk_ids:

            required_pairs.add(
                (question_id, chunk_id)
            )

missing = required_pairs - set(relevance_lookup)

if missing:

    print(f"Missing judgements: {len(missing)}")
    print("Examples:", sorted(missing)[:5])

    raise SystemExit(
        "Some Top-3 chunks are not judged."
    )


# ==========================================
# 6. CONSTRUCT COMMON IDEAL RANKING
# ==========================================

ideal_by_question = {}

# Only use judgements belonging to the current
# pooled top-3 evaluation results.

for question_id, chunk_id in required_pairs:

    relevance = relevance_lookup[
        (question_id, chunk_id)
    ]

    ideal_by_question.setdefault(
        question_id, []
    ).append(relevance)

for question_id, scores in ideal_by_question.items():

    ideal_by_question[question_id] = sorted(
        scores,
        reverse=True
    )[:TOP_K]


# ==========================================
# 7. CALCULATE QUESTION-LEVEL METRICS
# ==========================================

rows = []

for configuration in fusion_results:

    alpha = configuration["alpha"]
    beta = configuration["beta"]

    for result in configuration["questions"]:

        question_id = result["question_id"]
        top3 = result["top_candidates"][:TOP_K]

        scores = [
            relevance_lookup[
                (
                    question_id,
                    str(candidate["chunk_id"])
                )
            ]
            for candidate in top3
        ]

        ideal_scores = ideal_by_question[question_id]

        ideal_dcg = dcg(ideal_scores)

        ndcg = (
            dcg(scores) / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )

        rows.append({

            "question_id": question_id,

            "alpha": alpha,
            "beta": beta,

            "precision_at_3_strict": precision_at_k(
                scores,
                STRICT_THRESHOLD
            ),

            "precision_at_3_inclusive": precision_at_k(
                scores,
                INCLUSIVE_THRESHOLD
            ),

            "ndcg_at_3": ndcg,

            "reciprocal_rank_at_3_strict": reciprocal_rank(
                scores,
                STRICT_THRESHOLD
            ),

            "reciprocal_rank_at_3_inclusive": reciprocal_rank(
                scores,
                INCLUSIVE_THRESHOLD
            ),

            "mean_relevance_at_3": sum(scores) / TOP_K,

            "relevance_scores": str(scores),

            "ideal_relevance_scores": str(ideal_scores),

            "ideal_dcg": ideal_dcg

        })


# ==========================================
# 8. VALIDATE EVALUATION COMPLETENESS
# ==========================================

expected_rankings = (
    EXPECTED_QUESTIONS * EXPECTED_CONFIGURATIONS
)

if len(rows) != expected_rankings:

    raise ValueError(
        f"Expected {expected_rankings} rankings, "
        f"found {len(rows)}"
    )

details = pd.DataFrame(rows)

if details.duplicated(
    subset=["question_id", "alpha", "beta"]
).any():

    raise ValueError(
        "Duplicate question-configuration evaluations"
    )


# ==========================================
# 9. AGGREGATE METRICS BY CONFIGURATION
# ==========================================

summary = (
    details.groupby(
        ["alpha", "beta"],
        as_index=False
    )
    .agg(

        questions=("question_id", "count"),

        precision_at_3_strict=(
            "precision_at_3_strict",
            "mean"
        ),

        precision_at_3_inclusive=(
            "precision_at_3_inclusive",
            "mean"
        ),

        ndcg_at_3=(
            "ndcg_at_3",
            "mean"
        ),

        mrr_at_3_strict=(
            "reciprocal_rank_at_3_strict",
            "mean"
        ),

        mrr_at_3_inclusive=(
            "reciprocal_rank_at_3_inclusive",
            "mean"
        ),

        mean_relevance_at_3=(
            "mean_relevance_at_3",
            "mean"
        )
    )
)

if not (
    summary["questions"] == EXPECTED_QUESTIONS
).all():

    raise ValueError(
        "Incomplete evaluation for one or more configurations"
    )


# ==========================================
# 10. RANK FUSION CONFIGURATIONS
# ==========================================

summary = summary.sort_values(
    [
        "ndcg_at_3",
        "precision_at_3_strict",
        "mrr_at_3_strict"
    ],
    ascending=False
).reset_index(drop=True)


# ==========================================
# 11. DISPLAY EVALUATION RESULTS
# ==========================================

print("\n=== EVALUATION DATA SUMMARY ===")

print("Questions:", len(expected_questions))
print("Configurations:", len(fusion_results))
print("Evaluated rankings:", len(details))
print("Stored judgements:", len(relevance_lookup))
print("Current pooled judgements:", len(required_pairs))
print("Missing judgements:", len(missing))

print(
    "Questions with zero ideal DCG:",
    sum(
        dcg(scores) == 0
        for scores in ideal_by_question.values()
    )
)

print("\n=== TOP-3 FUSION EVALUATION ===")

print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)


# ==========================================
# 12. DISPLAY BEST CONFIGURATION
# ==========================================

best = summary.iloc[0]

print("\n=== BEST CONFIGURATION BY nDCG@3 ===")

print(f"Alpha (dense): {best['alpha']:.1f}")
print(f"Beta (BM25): {best['beta']:.1f}")

print(f"nDCG@3: {best['ndcg_at_3']:.4f}")

print(
    f"Precision@3 (strict): "
    f"{best['precision_at_3_strict']:.4f}"
)

print(
    f"Precision@3 (inclusive): "
    f"{best['precision_at_3_inclusive']:.4f}"
)

print(
    f"MRR@3 (strict): "
    f"{best['mrr_at_3_strict']:.4f}"
)

print(
    f"MRR@3 (inclusive): "
    f"{best['mrr_at_3_inclusive']:.4f}"
)

print(
    f"Mean relevance@3: "
    f"{best['mean_relevance_at_3']:.4f}"
)


# ==========================================
# 13. EXPORT RESULTS
# ==========================================

details.to_csv(
    DATA / "fusion_top3_details.csv",
    index=False
)

summary.to_csv(
    DATA / "fusion_top3_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
print("Details: data/fusion_top3_details.csv")
print("Comparison: data/fusion_top3_comparison.csv")
