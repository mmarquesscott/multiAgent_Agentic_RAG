import json
import math
from pathlib import Path

INPUT_FILE = Path("data/fusion_results.json")

with INPUT_FILE.open("r", encoding="utf-8") as f:
    dataset = json.load(f)

errors = []
total_rankings = 0

EXPECTED_QUESTIONS = 59
TOP_K = 3

if len(dataset) != 11:
    errors.append("Expected 11 weight combinations")

for config in dataset:

    alpha = config["alpha"]
    beta = config["beta"]
    questions = config["questions"]

    if not math.isclose(alpha + beta, 1.0):
        errors.append(f"Invalid weights: {alpha}, {beta}")

    if len(questions) != EXPECTED_QUESTIONS:
        errors.append(
            f"Alpha={alpha}: Incorrect question count"
        )

    for item in questions:

        total_rankings += 1

        question_id = item["question_id"]
        candidates = item["all_candidates"]
        top_candidates = item["top_candidates"]

        prefix = f"Alpha={alpha}, {question_id}"

        # 1. Validate candidate pool size
        if alpha in (0.0, 1.0):
            if len(candidates) != 20:
                errors.append(
                    f"{prefix}: Expected 20 candidates"
                )
        else:
            if not 20 <= len(candidates) <= 40:
                errors.append(
                    f"{prefix}: Invalid hybrid candidate count"
                )

        # 2. Validate unique candidate IDs
        ids = [c["chunk_id"] for c in candidates]

        if len(ids) != len(set(ids)):
            errors.append(f"{prefix}: Duplicate candidates")

        # 3. Validate retrieval membership and fusion scores
        for candidate in candidates:

            if alpha == 0.0:
                if not candidate["retrieved_by_bm25"]:
                    errors.append(
                        f"{prefix}: Invalid BM25 candidate"
                    )

            elif alpha == 1.0:
                if not candidate["retrieved_by_dense"]:
                    errors.append(
                        f"{prefix}: Invalid dense candidate"
                    )

            expected_score = (
                alpha * candidate["vector_score"]
                + beta * candidate["bm25_score"]
            )

            if not math.isclose(
                candidate["fusion_score"],
                expected_score,
                abs_tol=1e-9
            ):
                errors.append(
                    f"{prefix}: Incorrect fusion score"
                )

        # 4. Validate descending ranking
        scores = [
            c["fusion_score"] for c in candidates
        ]

        if scores != sorted(scores, reverse=True):
            errors.append(
                f"{prefix}: Incorrect ranking order"
            )

        # 5. Validate top-k selection
        if len(top_candidates) != TOP_K:
            errors.append(
                f"{prefix}: Incorrect top-k count"
            )

        if top_candidates != candidates[:TOP_K]:
            errors.append(
                f"{prefix}: Incorrect top-k selection"
            )

    print(
        f"Alpha={alpha:.1f}, "
        f"Beta={beta:.1f}, "
        f"Questions={len(questions)}"
    )

print("\n=== FUSION VALIDATION SUMMARY ===")
print("Weight combinations:", len(dataset))
print("Total rankings:", total_rankings)
print("Validation errors:", len(errors))

for error in errors[:20]:
    print(error)

if errors:
    raise SystemExit("Fusion validation failed.")

print("All fusion results successfully validated.")