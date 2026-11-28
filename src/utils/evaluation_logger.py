
import json
from pathlib import Path

import logging

logger = logging.getLogger(__name__)

OUTPUT_FILE = Path("data/rag_answer_evaluation.json")


def save_evaluation_record(record):
    question_id = record.get("question_id")

    if not question_id:
        raise ValueError(
            "question_id is required for evaluation logging."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load previously saved records
    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        records = []

    # Update an existing question, or append a new one
    question_id = record.get("question_id")

    if question_id is not None:
        records = [
            item for item in records
            if item.get("question_id") != question_id
        ]

    records.append(record)

    # Write to a temporary file, then replace the original
    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as f:
        json.dump(
            records,
            f,
            indent=2,
            ensure_ascii=False
        )

    temporary_file.replace(OUTPUT_FILE)

    logger.info("Saved evaluation record: %s", question_id)
