
import json
import pandas as pd
from pathlib import Path

DATA = Path("data")

# Load the fusion results
fusion = pd.read_csv(
    DATA / "fusion_table.csv",
    dtype={"question_id": str, "top_chunk_id": str}
)




# Load the LLM relevance judgments
with (DATA / "llm_relevance_judgments.json").open(
    encoding="utf-8"
) as f:
    judgments = json.load(f)

# Map question + chunk ID to its relevance
lookup = {
    (v["question_id"], v["chunk_id"]): v["relevance"]
    for v in judgments.values()
}

fusion["llm_relevance"] = [
    lookup.get((qid, chunk_id))
    for qid, chunk_id in zip(
        fusion["question_id"],
        fusion["top_chunk_id"]
    )
]

# Check that every top-1 result has a judgment
missing = fusion["llm_relevance"].isna().sum()
print(f"Missing top-1 judgments: {missing}")

if missing:
    print(
        fusion.loc[
            fusion["llm_relevance"].isna(),
            ["question_id", "alpha", "top_chunk_id"]
        ].head(10)
    )
    raise SystemExit(
        "Some top-1 chunks are unjudged. "
        "Complete these before comparing weights."
    )

# Calculate metrics for each fusion configuration
fusion["relevant"] = (
    fusion["llm_relevance"] >= 1
).astype(int)

# At rank 1, nDCG is 1 for relevance 2,
# 1/3 for relevance 1, and 0 for relevance 0,
# assuming ideal relevance grade 2 for each question.
fusion["ndcg_at_1"] = (
    (2 ** fusion["llm_relevance"] - 1) / 3
)

summary = (
    fusion.groupby(["alpha", "beta"])
    .agg(
        questions=("question_id", "count"),
        precision_at_1=("relevant", "mean"),
        mean_relevance=("llm_relevance", "mean"),
        graded_score_at_1=("ndcg_at_1", "mean")
    )
    .reset_index()
)

summary = summary.sort_values(
    ["precision_at_1", "graded_score_at_1"],
    ascending=False
)

print("\nFUSION WEIGHT COMPARISON")
print(summary.to_string(index=False))

best = summary.iloc[0]

print("\nBEST TOP-1 CONFIGURATION")
print(f"Alpha (dense): {best['alpha']:.1f}")
print(f"Beta (BM25): {best['beta']:.1f}")
print(f"Precision@1: {best['precision_at_1']:.3f}")

summary.to_csv(
    DATA / "llm_fusion_comparison.csv",
    index=False
)

fusion.to_csv(
    DATA / "fusion_table_llm_evaluated.csv",
    index=False
)

print("\nEvaluation files saved.")
