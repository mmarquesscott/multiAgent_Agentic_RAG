
import json
from pathlib import Path

INPUT_FILE = Path("./data/retrieval_candidates.json")
OUTPUT_FILE = Path("./data/fusion_results.json")

ALPHA_VALUES = [
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 1.0
]


TOP_K = 3


def calculate_fusion_score(candidate, alpha):
    vector_score = float(candidate.get("vector_score", 0.0))
    bm25_score = float(candidate.get("bm25_score", 0.0))

    beta = 1 - alpha

    return (
        alpha * vector_score
        + beta * bm25_score
    )


def calculate_fusion_for_all_questions(dataset, alpha, top_k):
    results = []

    for item in dataset:
        question_id = item["question_id"]
        candidates = item["candidates"]

        # Pure BM25 baseline
        if alpha == 0.0:
            candidates = [
                candidate for candidate in candidates
                if candidate["retrieved_by_bm25"]
            ]

        # Pure dense baseline
        elif alpha == 1.0:
            candidates = [
                candidate for candidate in candidates
                if candidate["retrieved_by_dense"]
            ]

        # Hybrid configurations retain the combined candidate pool

        scored_candidates = []

        for candidate in candidates:
            fusion_score = calculate_fusion_score(
                candidate, alpha
            )

            scored_candidates.append({
                "chunk_id": candidate["chunk_id"],
                "distance": candidate.get("distance"),
                "vector_score": candidate["vector_score"],
                "bm25_score": candidate["bm25_score"],
                "retrieved_by_dense": candidate["retrieved_by_dense"],
                "retrieved_by_bm25": candidate["retrieved_by_bm25"],
                "fusion_score": fusion_score,
                "relevance": candidate.get("relevance")
            })

        # Rank candidates by fusion score
        ranked_candidates = sorted(
            scored_candidates,
            key=lambda x: (
                -x["fusion_score"],
                x["chunk_id"]
            )
        )

        # Assign ranking positions
        for rank, candidate in enumerate(
            ranked_candidates, start=1
        ):
            candidate["rank"] = rank

        results.append({
            "question_id": question_id,
            "alpha": alpha,
            "beta": round(1 - alpha, 2),
            "top_k": top_k,
            "top_candidates": ranked_candidates[:top_k],
            "all_candidates": ranked_candidates
        })

        print(
            f"{question_id}: "
            f"ranked {len(ranked_candidates)} candidates"
        )

    return results


def main():
    with INPUT_FILE.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_results = []

    for alpha in ALPHA_VALUES:
        results = calculate_fusion_for_all_questions(
            dataset,
            alpha=alpha,
            top_k=TOP_K
        )
        all_results.append({
            "alpha": round(alpha, 1),
            "beta": round(1 - alpha, 1),
            "questions": results
        })

        print(
            f"Processed alpha={alpha:.1f}, "
            f"beta={1-alpha:.1f}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nTotal weight combinations: {len(all_results)}")
    print(f"Questions per combination: {len(dataset)}")
    print(f"Saved results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
