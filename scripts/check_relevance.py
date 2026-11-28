import json

with open("data/evaluation_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

q = next(q for q in questions if q["question_id"] == "Q0001")

chunk_id = (
    "https://www.hra.nhs.uk/about-us/governance/"
    "privacy-notice_h_61dc77e05c17214b"
)

print("Relevance:", q["relevance_scores"].get(chunk_id))