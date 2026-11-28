
import json
import shutil
from pathlib import Path
from datetime import datetime

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "evaluation_questions.json"
EVALUATION_FILE = BASE_DIR / "data" / "rag_answer_evaluation.json"


def main():
    # Load original questions
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # Load existing evaluation records
    with open(EVALUATION_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Create lookup using question_id
    question_lookup = {
        q["question_id"]: q["question"]
        for q in questions
    }

    # Create backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = EVALUATION_FILE.with_name(
        f"rag_answer_evaluation_backup_{timestamp}.json"
    )

    shutil.copy2(EVALUATION_FILE, backup_file)
    print(f"Backup created: {backup_file}")

    repaired = 0
    unchanged = 0
    missing_ids = []
    empty_answers = []

    for record in records:
        question_id = record.get("question_id")

        if question_id not in question_lookup:
            missing_ids.append(question_id)
            continue

        original_question = question_lookup[question_id]
        saved_question = record.get("question")

        if saved_question != original_question:
            # Preserve the previous question when useful
            if saved_question and not record.get("processed_question"):
                record["processed_question"] = saved_question

            # Restore exact original question
            record["question"] = original_question

            repaired += 1
            print(f"Repaired: {question_id}")
        else:
            unchanged += 1

        # Check generated answer
        if not record.get("generated_answer"):
            empty_answers.append(question_id)

    # Save repaired records
    with open(EVALUATION_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("EVALUATION REPAIR COMPLETED")
    print("=" * 50)
    print(f"Total records: {len(records)}")
    print(f"Repaired questions: {repaired}")
    print(f"Unchanged questions: {unchanged}")
    print(f"Unknown question IDs: {len(missing_ids)}")
    print(f"Records with empty answers: {len(empty_answers)}")

    if missing_ids:
        print("Unknown IDs:", missing_ids)

    if empty_answers:
        print("Empty answers:", empty_answers)


if __name__ == "__main__":
    main()
