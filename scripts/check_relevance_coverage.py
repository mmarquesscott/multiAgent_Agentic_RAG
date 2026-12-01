import json
from pathlib import Path

DATA = Path("data")

FUSION_FILE = DATA / "fusion_results.json"
JUDGMENTS_FILE = DATA / "llm_relevance_judgments.json"
OUTPUT_FILE = DATA / "missing_relevance_judgments.json"

# Load fusion results
with FUSION_FILE.open("r", encoding="utf-8") as f:
    fusion_results = json.load(f)

# Load existing relevance judgements
with JUDGMENTS_FILE.open("r", encoding="utf-8") as f:
    judgments = json.load(f)

# Build lookup of existing valid judgements
existing_judgments = {
    (v["question_id"], str(v["chunk_id"])): int(v["relevance"])
    for v in judgments.values()
    if v.get("relevance") is not None
}

# Collect unique question-chunk pairs across
# all 11 configurations
required_pairs = set()
total_positions = 0

for config in fusion_results:
    for item in config["questions"]:

        question_id = item["question_id"]

        for candidate in item["top_candidates"]:

            required_pairs.add(
                (question_id, str(candidate["chunk_id"]))
            )

            total_positions += 1

# Identify existing and missing judgements
existing_pairs = set(existing_judgments)

covered_pairs = required_pairs & existing_pairs
missing_pairs = required_pairs - existing_pairs
unused_pairs = existing_pairs - required_pairs

# Calculate coverage
coverage = (
    len(covered_pairs) / len(required_pairs) * 100
    if required_pairs else 0.0
)

# Save missing judgements
missing_judgments = [
    {
        "question_id": question_id,
        "chunk_id": chunk_id
    }
    for question_id, chunk_id in sorted(missing_pairs)
]

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(
        missing_judgments,
        f,
        indent=2,
        ensure_ascii=False
    )

# Print summary
print("\n=== RELEVANCE JUDGEMENT COVERAGE ===")

print("Total top-k positions:", total_positions)
print("Unique required judgements:", len(required_pairs))
print("Existing judgements:", len(existing_pairs))
print("Reusable judgements:", len(covered_pairs))
print("Missing judgements:", len(missing_pairs))
print("Unused existing judgements:", len(unused_pairs))
print(f"Coverage: {coverage:.2f}%")

print("\nMissing judgements saved to:", OUTPUT_FILE)