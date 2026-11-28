
import json
from pathlib import Path

questions_path = Path("data/evaluation_questions.json")
candidates_path = Path("data/retrieval_candidates.json")
output_path = Path("data/retrieval_candidates_labelled.json")

questions = json.loads(
    questions_path.read_text(encoding="utf-8")
)

results = json.loads(
    candidates_path.read_text(encoding="utf-8")
)

labels_by_question = {
    q["question_id"]: q.get("relevance_scores", {})
    for q in questions
}

labelled = 0
unjudged = 0
relevance_counts = {0: 0, 1: 0, 2: 0}

for result in results:
    question_id = result["question_id"]

    if question_id not in labels_by_question:
        raise ValueError(
            f"No evaluation question found for {question_id}"
        )

    labels = labels_by_question[question_id]

    for candidate in result["candidates"]:
        chunk_id = candidate["chunk_id"]

        relevance = labels.get(chunk_id)
        candidate["relevance"] = relevance

        if relevance is None:
            unjudged += 1
        else:
            if relevance not in relevance_counts:
                raise ValueError(
                    f"Invalid relevance score: {relevance}"
                )

            labelled += 1
            relevance_counts[relevance] += 1

# Save the updated candidates
output_path.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n--- Relevance propagation summary ---")
print("Labelled candidates:", labelled)
print("Unjudged candidates:", unjudged)
print("Relevance 0:", relevance_counts[0])
print("Relevance 1:", relevance_counts[1])
print("Relevance 2:", relevance_counts[2])
print("Saved to:", output_path)

# Verify Q0001
target_chunk = (
    "https://www.hra.nhs.uk/about-us/governance/"
    "privacy-notice_h_61dc77e05c17214b"
)

for result in results:
    if result["question_id"] == "Q0001":
        for candidate in result["candidates"]:
            if candidate["chunk_id"] == target_chunk:
                print(
                    "\nQ0001 privacy-notice relevance:",
                    candidate["relevance"]
                )
