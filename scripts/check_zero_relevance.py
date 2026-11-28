
import json
from pathlib import Path

QUESTIONS_FILE = Path("data/evaluation_questions.json")

with QUESTIONS_FILE.open(encoding="utf-8") as f:
    questions = json.load(f)

for question in questions:
    scores = question.get("relevance_scores", {})

    for chunk_id in question.get("relevant_chunk_ids", []):
        if scores.get(chunk_id) == 0:
            print("\n" + "=" * 70)
            print("Question ID:", question["question_id"])
            print("Question:", question["question"])
            print("Question type:", question.get("question_type"))
            print("Chunk ID:", chunk_id)
            print("Relevance score:", scores[chunk_id])
