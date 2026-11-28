
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "data/evaluation_questions.json",
          encoding="utf-8") as f:
    questions = json.load(f)

with open(BASE_DIR / "data/rag_answer_evaluation.json",
          encoding="utf-8") as f:
    records = json.load(f)

original = {
    q["question_id"]: q["question"]
    for q in questions
}

counts = Counter(r.get("question_id") for r in records)

saved_ids = set(counts)
expected_ids = set(original)

missing = sorted(expected_ids - saved_ids)
unknown = sorted(saved_ids - expected_ids)
duplicates = [
    qid for qid, count in counts.items()
    if count > 1
]

mismatched = [
    r.get("question_id")
    for r in records
    if r.get("question_id") in original
    and r.get("question") != original[r["question_id"]]
]

empty_answers = [
    r.get("question_id")
    for r in records
    if not r.get("generated_answer")
]

print("\nEVALUATION VALIDATION")
print("-" * 40)
print("Expected questions:", len(questions))
print("Saved records:", len(records))
print("Missing IDs:", missing)
print("Unknown IDs:", unknown)
print("Duplicate IDs:", duplicates)
print("Mismatched questions:", mismatched)
print("Empty answers:", empty_answers)

if not any([
    missing, unknown, duplicates,
    mismatched, empty_answers
]):
    print("\nSUCCESS: All evaluation records validated.")
else:
    print("\nWARNING: Some records require attention.")
