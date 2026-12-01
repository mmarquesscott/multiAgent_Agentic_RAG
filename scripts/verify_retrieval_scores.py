import json
import math
from pathlib import Path

INPUT_FILE = Path("data/retrieval_candidates.json")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    dataset = json.load(f)

errors = []

for item in dataset:
    question_id = item["question_id"]
    candidates = item["candidates"]

        # Validate retrieval membership fields
    for candidate in candidates:

        dense = candidate.get("retrieved_by_dense")
        bm25 = candidate.get("retrieved_by_bm25")

        if not isinstance(dense, bool) or not isinstance(bm25, bool):
            errors.append(
                f"{question_id}: Missing or invalid membership flags"
            )
            continue

        if not dense and not bm25:
            errors.append(
                f"{question_id}: Candidate has no retrieval source"
            )

        if dense != (candidate.get("distance") is not None):
            errors.append(
                f"{question_id}: Dense membership and distance mismatch"
            )

        if not dense and candidate["vector_score"] != 0.0:
            errors.append(
                f"{question_id}: Unexpected dense score"
            )

        if not bm25 and candidate["bm25_score"] != 0.0:
            errors.append(
                f"{question_id}: Unexpected BM25 score"
            )

    # Count candidates retrieved by each method
    dense_count = sum(
        c.get("retrieved_by_dense") is True
        for c in candidates
    )

    bm25_count = sum(
        c.get("retrieved_by_bm25") is True
        for c in candidates
    )

    overlap_count = sum(
        c.get("retrieved_by_dense") is True
        and c.get("retrieved_by_bm25") is True
        for c in candidates
    )

    # Validate candidate counts
    if dense_count != 20:
        errors.append(
            f"{question_id}: Expected 20 dense candidates, "
            f"found {dense_count}"
        )

    if bm25_count != 20:
        errors.append(
            f"{question_id}: Expected 20 BM25 candidates, "
            f"found {bm25_count}"
        )

    if len(candidates) != dense_count + bm25_count - overlap_count:
        errors.append(
            f"{question_id}: Incorrect candidate union"
        )

    print(
        f"{question_id}: "
        f"Dense={dense_count}, "
        f"BM25={bm25_count}, "
        f"Overlap={overlap_count}, "
        f"Union={len(candidates)}"
    )

    dense_candidates = [
        c for c in candidates
        if c.get("distance") is not None
    ]

    if len(dense_candidates) != 20:
        errors.append(
            f"{question_id}: "
            f"{len(dense_candidates)} dense candidates"
        )

    if not dense_candidates:
        continue

    # Verify distance-derived normalisation
    similarities = [
        1 / (1 + c["distance"])
        for c in dense_candidates
    ]

    minimum = min(similarities)
    maximum = max(similarities)

    for candidate, similarity in zip(
        dense_candidates, similarities
    ):
        expected = (
            (similarity - minimum) / (maximum - minimum)
            if maximum != minimum
            else 1.0
        )

        if not math.isclose(
            candidate["vector_score"],
            expected,
            abs_tol=1e-6
        ):
            errors.append(
                f"{question_id}: Incorrect dense score "
                f"for {candidate['chunk_id']}"
            )

    if len(candidates) > 40:
        errors.append(
            f"{question_id}: More than 40 candidates"
        )

    ids = [c["chunk_id"] for c in candidates]

    if len(ids) != len(set(ids)):
        errors.append(
            f"{question_id}: Duplicate chunk IDs"
        )

print("Total questions:", len(dataset))
print("Validation errors:", len(errors))

for error in errors[:20]:
    print(error)

if errors:
    raise SystemExit("Retrieval validation failed.")

print("All retrieval scores successfully validated.")