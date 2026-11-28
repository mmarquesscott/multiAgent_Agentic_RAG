
import json
from pathlib import Path

questions_path = Path("data/evaluation_questions.json")
candidates_path = Path("data/retrieval_candidates.json")

questions = json.loads(questions_path.read_text(encoding="utf-8"))
results = json.loads(candidates_path.read_text(encoding="utf-8"))

labels_by_question = {
    q["question_id"]: q.get("relevance_scores", {})
    for q in questions
}

updated = 0

for result in results:
    labels = labels_by_question.get(result["question_id"], {})

    for candidate in result["candidates"]:
        chunk_id = candidate["chunk_id"]
        candidate["relevance"] = labels.get(chunk_id)

        if candidate["relevance"] is not None:
            updated += 1

output_path = Path("data/retrieval_candidates_labelled.json")
output_path.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"Labelled candidate entries: {updated}")
print(f"Saved to: {output_path}")
