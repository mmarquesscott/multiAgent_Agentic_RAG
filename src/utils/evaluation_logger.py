"""Local, sequential evaluation logging; preserve every distinct run."""
import json
import logging
import os
import tempfile
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from copy import deepcopy

logger = logging.getLogger(__name__)
OUTPUT_FILE = Path("data/rag_answer_evaluation.json")


def json_evidence(value):
    """Preserve structured evidence, including LangChain tool actions."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Evidence dictionary keys must be strings")
        return {k: json_evidence(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_evidence(v) for v in value]
    if isinstance(value, (datetime, Path)):
        return str(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return {"object_type": type(value).__name__,
                "data": json_evidence(dump(mode="json"))}
    raise TypeError(f"Unsupported evaluation evidence: {type(value).__name__}")


def save_evaluation_record(record):
    record = json_evidence(record)
    if not isinstance(record.get("question_id"), str) or not record["question_id"].strip():
        raise ValueError("question_id is required for evaluation logging.")
    record.setdefault("run_id", uuid4().hex)
    record.setdefault("recorded_at_utc", datetime.now(timezone.utc).isoformat())
    if not isinstance(record["run_id"], str) or not record["run_id"].strip():
        raise ValueError("run_id must be a non-empty string")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as f:
            records = json.load(f)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Invalid existing evaluation record collection")
    if any(r.get("run_id") == record["run_id"] for r in records):
        raise ValueError("Duplicate evaluation run_id")
    records.append(record)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                dir=OUTPUT_FILE.parent, delete=False, suffix=".tmp") as f:
            temporary = Path(f.name)
            json.dump(records, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(OUTPUT_FILE)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    logger.info("Saved evaluation record: %s / %s", record["question_id"], record["run_id"])
    return deepcopy(record)
