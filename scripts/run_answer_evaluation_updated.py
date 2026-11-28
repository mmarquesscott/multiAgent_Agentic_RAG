"""Generate RAG answers and merge verified references for RAGAS evaluation.

Input:  data/evaluation_questions.json
Output: data/rag_answer_evaluation.json (initially written by the RAG logger)

Run from the project root:
    python -m scripts.run_answer_evaluation_updated --question-id Q0002
    python -m scripts.run_answer_evaluation_updated --limit 4
    python -m scripts.run_answer_evaluation_updated
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

QUESTIONS_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"
RESULTS_FILE = PROJECT_ROOT / "data" / "rag_answer_evaluation.json"
ALLOWED_TYPES = {"exact_match", "semantic", "domain_specific", "procedural"}


def read_records(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return records


def save_records(path, records):
    """Write atomically so a failed write does not truncate prior results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def verified_reference(item):
    """Only expose a reference to RAGAS if it was explicitly verified."""
    source = item.get("reference_source")
    reference = item.get("reference")
    verified = isinstance(source, dict) and source.get("verified") is True
    return reference.strip() if verified and isinstance(reference, str) and reference.strip() else None


def merge_metadata(record, question_item):
    """Preserve logger output, while copying authoritative evaluation metadata."""
    updated = dict(record)
    updated["question_id"] = question_item["question_id"]
    updated["question"] = question_item["question"]
    updated["question_type"] = question_item["question_type"]
    updated["reference"] = verified_reference(question_item)
    updated["reference_source"] = question_item.get("reference_source")
    for field in ("classification_reason", "relevant_chunk_ids", "source", "relevance_scores"):
        if field in question_item:
            updated[field] = question_item[field]
    return updated


def matching_answer(records, question_item):
    """Find a completed answer for this ID AND the exact same question."""
    for record in reversed(records):
        if (record.get("question_id") == question_item["question_id"]
                and record.get("question") == question_item["question"]
                and isinstance(record.get("generated_answer"), str)
                and record["generated_answer"].strip()):
            return record
    return None


def upsert_answer(records, question_item):
    """Update matching record; leave unrelated and older records intact."""
    record = matching_answer(records, question_item)
    if record is None:
        raise RuntimeError(f"No saved answer for {question_item['question_id']} and its current question text")
    # Remove duplicate records for the same ID only when they have the same question.
    result = [r for r in records if not (
        r.get("question_id") == question_item["question_id"]
        and r.get("question") == question_item["question"]
    )]
    result.append(merge_metadata(record, question_item))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id", help="Run one question, e.g. Q0002")
    parser.add_argument("--limit", type=int, help="Maximum number of selected questions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    questions = read_records(QUESTIONS_FILE)
    if not questions:
        raise RuntimeError(f"No questions found in {QUESTIONS_FILE}")

    ids = [q.get("question_id") for q in questions]
    if any(not qid for qid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be nonempty and unique")

    selected = [q for q in questions if q.get("question_type") in ALLOWED_TYPES]
    if args.question_id:
        selected = [q for q in selected if q["question_id"] == args.question_id]
        if not selected:
            raise ValueError(f"Question {args.question_id} not found among the four supported types")
    if args.limit is not None:
        selected = selected[:args.limit]

    print(f"Loaded {len(questions)} questions; selected {len(selected)} (excluding multi_hop/other types).")
    if not selected:
        return

    # Lazy imports allow checking/updating completed answers without initialising RAG.
    agent = None
    normalizer = None
    successful = skipped = failed = 0

    for index, item in enumerate(selected, start=1):
        qid = item["question_id"]
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            print(f"[{index}/{len(selected)}] Invalid question for {qid}")
            failed += 1
            continue

        try:
            records = read_records(RESULTS_FILE)
            existing = matching_answer(records, item)
            if existing is not None:
                # Important: refresh reference/verification even when answer already exists.
                save_records(RESULTS_FILE, upsert_answer(records, item))
                print(f"[{index}/{len(selected)}] {qid}: already answered; reference metadata refreshed")
                skipped += 1
                continue

            if any(r.get("question_id") == qid for r in records):
                raise ValueError(
                    f"{qid} already exists with a different question or incomplete answer. "
                    "Resolve the old record before reusing this ID."
                )

            if agent is None:
                from scripts.ask_question_multi_agent import create_rag_agent
                from src.retrieval.semantic_query_expander import SemanticQueryExpander
                from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
                agent = create_rag_agent()
                normalizer = SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY)

            query_info = normalizer.expand(question)
            expanded_question = query_info["expanded_query"]
            print(f"[{index}/{len(selected)}] Generating {qid} ({item['question_type']})")
            agent.answer(
                question=question,
                expanded_question=expanded_question,
                evaluation_mode=True,
                question_id=qid,
                question_type=item["question_type"],
            )

            # The agent's evaluation logger is responsible for writing this record.
            records = read_records(RESULTS_FILE)
            if matching_answer(records, item) is None:
                raise RuntimeError(
                    f"RAG logger did not save a matching answer for {qid} in {RESULTS_FILE}. "
                    "Check the logger and ensure it stores the original question."
                )
            updated = upsert_answer(records, item)
            save_records(RESULTS_FILE, updated)
            print(f"  Saved {qid}; verified reference: {verified_reference(item) is not None}")
            successful += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR {qid}: {exc}")
            traceback.print_exc()

    print(f"\nFinished: {successful} generated, {skipped} reused, {failed} failed")
    print(f"Results: {RESULTS_FILE}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
