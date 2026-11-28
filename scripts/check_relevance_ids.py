
import json
from pathlib import Path

QUESTIONS_FILE = Path("data/evaluation_questions.json")
CANDIDATES_FILE = Path("data/retrieval_candidates.json")

with QUESTIONS_FILE.open(encoding="utf-8") as f:
    questions = json.load(f)

with CANDIDATES_FILE.open(encoding="utf-8") as f:
    retrieval_results = json.load(f)

questions_by_id = {
    q["question_id"]: q for q in questions
}

exact_matches = 0
same_source_matches = 0
no_matches = 0
zero_relevance_labels = 0

def source_url(chunk_id):
    return chunk_id.rsplit("_h_", 1)[0]

for result in retrieval_results:
    question_id = result["question_id"]
    question = questions_by_id[question_id]

    relevant_ids = set(
        question.get("relevant_chunk_ids", [])
    )

    candidates = result["candidates"]
    candidate_ids = {
        c["chunk_id"] for c in candidates
    }

    exact = relevant_ids & candidate_ids

    relevant_sources = {
        source_url(chunk_id)
        for chunk_id in relevant_ids
    }

    candidate_sources = {
        source_url(chunk_id)
        for chunk_id in candidate_ids
    }

    same_sources = relevant_sources & candidate_sources

    if exact:
        exact_matches += 1
    elif same_sources:
        same_source_matches += 1
        print(f"{question_id}: Same source, different chunk ID")
    else:
        no_matches += 1
        print(f"{question_id}: No matching source or chunk")

    for chunk_id in relevant_ids:
        if question.get("relevance_scores", {}).get(chunk_id) == 0:
            zero_relevance_labels += 1

print("\n--- Evaluation diagnostics ---")
print("Exact chunk matches:", exact_matches)
print("Same source, different chunk:", same_source_matches)
print("No matches:", no_matches)
print("Relevant IDs labelled zero:", zero_relevance_labels)
