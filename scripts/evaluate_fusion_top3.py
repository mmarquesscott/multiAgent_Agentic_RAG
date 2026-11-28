
import json
import math
from pathlib import Path

import pandas as pd

DATA = Path("data")

with open(DATA / "fusion_results.json", encoding="utf-8") as f:
    fusion_results = json.load(f)

with open(DATA / "llm_relevance_judgments.json", encoding="utf-8") as f:
    judgments = json.load(f)

# Map each question-chunk pair to its relevance score
relevance_lookup = {
    (v["question_id"], str(v["chunk_id"])): int(v["relevance"])
    for v in judgments.values()
}

def dcg(scores):
    return sum(
        (2**score - 1) / math.log2(rank + 2)
        for rank, score in enumerate(scores)
    )

# Use a common ideal ranking across all fusion configurations
# for each question, based on all judged Top-3 candidates.
ideal_by_question = {}

for (question_id, chunk_id), relevance in relevance_lookup.items():
    ideal_by_question.setdefault(question_id, []).append(relevance)

for question_id, scores in ideal_by_question.items():
    ideal_by_question[question_id] = sorted(
        scores, reverse=True
    )[:3]

rows = []
missing = set()

for configuration in fusion_results:
    alpha = configuration["alpha"]
    beta = configuration["beta"]

    for result in configuration["questions"]:
        question_id = result["question_id"]
        top3 = result["top_candidates"][:3]

        scores = []

        for candidate in top3:
            chunk_id = str(candidate["chunk_id"])
            key = (question_id, chunk_id)

            if key not in relevance_lookup:
                missing.add(key)
                continue

            scores.append(relevance_lookup[key])

        if len(scores) != 3:
            continue

        ideal_dcg = dcg(
            ideal_by_question[question_id]
        )

        ndcg = (
            dcg(scores) / ideal_dcg
            if ideal_dcg > 0 else 0.0
        )

        rows.append({
            "question_id": question_id,
            "alpha": alpha,
            "beta": beta,
            "precision_at_3": sum(
                score >= 1 for score in scores
            ) / 3,
            "ndcg_at_3": ndcg,
            "mean_relevance_at_3": sum(scores) / 3,
            "relevance_scores": str(scores)
        })

if missing:
    print(f"Missing judgments: {len(missing)}")
    print("Examples:", sorted(missing)[:5])
    raise SystemExit(
        "Some Top-3 chunks are not judged."
    )

details = pd.DataFrame(rows)

summary = (
    details.groupby(["alpha", "beta"], as_index=False)
    .agg(
        questions=("question_id", "count"),
        precision_at_3=("precision_at_3", "mean"),
        ndcg_at_3=("ndcg_at_3", "mean"),
        mean_relevance_at_3=("mean_relevance_at_3", "mean")
    )
)

summary = summary.sort_values(
    ["ndcg_at_3", "precision_at_3"],
    ascending=False
)

print("\nTOP-3 FUSION EVALUATION")
print(summary.to_string(index=False))

best = summary.iloc[0]

print("\nBEST CONFIGURATION BY nDCG@3")
print(f"Alpha (dense): {best['alpha']:.1f}")
print(f"Beta (BM25): {best['beta']:.1f}")
print(f"nDCG@3: {best['ndcg_at_3']:.4f}")
print(f"Precision@3: {best['precision_at_3']:.4f}")

details.to_csv(
    DATA / "fusion_top3_details.csv",
    index=False
)

summary.to_csv(
    DATA / "fusion_top3_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
