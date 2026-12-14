import csv
import json
import math
import hashlib
import statistics
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone

ROOT = Path("data/experiments/E0_chunking_strategies_v2")
DATA = ROOT / "relevance_evaluation"
OUTPUT = DATA / "final_results"

CONFIGURATIONS = [
    "E0-C2", "E0-C6", "E0-C7"
]

BASELINE = "E0-C2"
TOP_K = 3
THRESHOLD = 2
MAX_GRADE = 2

METRICS = [
    "precision_at_3",
    "ndcg_at_3",
    "mrr_at_3",
    "mean_relevance_at_3"
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def save_csv(path, rows):
    require(bool(rows), f"Empty CSV: {path}")

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# ==================================================
# 1. LOAD AND VALIDATE FROZEN INPUTS
# ==================================================

manifest_path = DATA / "relevance_manifest.json"
completion_path = DATA / "judging_completion.json"
pool_path = DATA / "relevance_pool.json"
rankings_path = DATA / "ranking_positions.json"
judgements_path = DATA / "llm_relevance_judgements.json"

manifest = load(manifest_path)
completion = load(completion_path)
pool = load(pool_path)
positions = load(rankings_path)
checkpoint = load(judgements_path)

judgements = checkpoint["judgements"]
identity = checkpoint["identity"]

require(
    completion["all_validations_passed"],
    "Judging validation failed"
)

require(
    file_hash(judgements_path)
    == completion["judgements_sha256"],
    "Judgement file hash mismatch"
)

require(
    file_hash(manifest_path)
    == completion["relevance_manifest_sha256"],
    "Relevance manifest hash mismatch"
)

require(
    file_hash(pool_path)
    == manifest["outputs"]["relevance_pool_sha256"],
    "Relevance pool hash mismatch"
)

require(
    file_hash(rankings_path)
    == manifest["outputs"]["ranking_positions_sha256"],
    "Ranking positions hash mismatch"
)

require(
    identity["pool_sha256"] == file_hash(pool_path),
    "Checkpoint pool hash mismatch"
)

require(
    identity["relevance_manifest_sha256"]
    == file_hash(manifest_path),
    "Checkpoint manifest mismatch"
)

require(
    identity["model"] == "gpt-4.1-mini-2025-04-14"
    and identity["temperature"] == 0,
    "Unexpected judge configuration"
)

require(
    identity["prompt_sha256"]
    == manifest["judge"]["system_prompt_sha256"],
    "Judge prompt mismatch"
)

for path, expected_hash in manifest["inputs"].items():

    require(
        file_hash(Path(path)) == expected_hash,
        f"Frozen input changed: {path}"
    )

require(
    len(pool) == len(judgements) == 524,
    "Invalid relevance pool size"
)

require(
    len(positions) == 531,
    "Invalid ranking position count"
)

pool_lookup = {
    r["pair_id"]: r for r in pool
}

require(
    len(pool_lookup) == 524,
    "Duplicate pool identifiers"
)

require(
    set(pool_lookup) == set(judgements),
    "Judgement coverage mismatch"
)


# ==================================================
# 2. VALIDATE EVERY RELEVANCE JUDGEMENT
# ==================================================

reused_path = DATA / "reused_judgements.json"
reused = load(reused_path)
require(file_hash(reused_path) == manifest["outputs"]["reused_judgements_sha256"] == identity["reused_judgements_sha256"], "Reuse hash mismatch")
require(len(reused) == completion["reused_judgements"] == 187, "Reuse count mismatch")
require(completion["fresh_llm_judgements"] == len(judgements) - len(reused) == 337, "New count mismatch")
require(all(judgements.get(k) == v for k, v in reused.items()), "Reused judgement changed")
require(manifest["validation_status"] == "PASSED", "Pool validation failed")
require({r["pair_id"] for r in positions} == set(pool_lookup), "Ranking coverage mismatch")
for r in pool:
    require(r["pair_id"] == digest(json.dumps([r["question_id"], r["source"], r["content"]], ensure_ascii=False)), "Pair identity mismatch")

llm_grades = {}
adjusted_grades = {}
override_records = []

for pair_id, record in pool_lookup.items():

    judgement = judgements[pair_id]

    require(
        judgement["pair_id"] == pair_id,
        "Pair identifier mismatch"
    )

    require(
        judgement["question_id"] == record["question_id"],
        "Question identifier mismatch"
    )

    require(
        judgement["question_sha256"]
        == record["question_sha256"]
        == digest(record["question"]),
        "Question hash mismatch"
    )

    require(
        judgement["content_sha256"]
        == record["content_sha256"]
        == digest(record["content"]),
        "Content hash mismatch"
    )

    grade = judgement["relevance"]

    require(
        type(grade) is int and grade in (0, 1, 2),
        f"Invalid relevance grade: {pair_id}"
    )

    require(
        isinstance(judgement["reason"], str)
        and bool(judgement["reason"].strip()),
        "Missing relevance explanation"
    )

    llm_grades[pair_id] = grade
    adjusted_grades[pair_id] = grade

    override = record["human_override"]

    if override is not None:

        human_grade = override["relevance"]

        require(
            type(human_grade) is int
            and human_grade in (0, 1, 2),
            "Invalid human grade"
        )

        adjusted_grades[pair_id] = human_grade

        override_records.append({
            "pair_id": pair_id,
            "question_id": record["question_id"],
            "configurations": "|".join(
                record["configurations"]
            ),
            "llm_grade": grade,
            "human_grade": human_grade,
            "changed": grade != human_grade,
            "grade_difference": human_grade - grade
        })

require(
    len(override_records) == 26,
    "Unexpected human override count"
)

require(
    Counter(llm_grades.values())
    == Counter({0: 167, 1: 196, 2: 161}),
    "Unexpected grade distribution"
)

require(
    {
        j["response_model"]
        for j in judgements.values()
    } == {"gpt-4.1-mini-2025-04-14"},
    "Unexpected response model"
)


# ==================================================
# 3. RECONSTRUCT ORIGINAL RANKINGS
# ==================================================

rankings = defaultdict(list)

for position in positions:

    config = position["configuration"]
    qid = position["question_id"]
    pair_id = position["pair_id"]

    require(config in CONFIGURATIONS, "Unknown config")
    require(pair_id in pool_lookup, "Unknown pair")

    record = pool_lookup[pair_id]

    require(
        record["question_id"] == qid,
        "Ranking question mismatch"
    )

    require(
        config in record["configurations"],
        "Ranking configuration mismatch"
    )

    require(
        position["chunk_id"] in record["chunk_ids"],
        "Ranking chunk mismatch"
    )

    rankings[(config, qid)].append(position)

question_ids = sorted({
    r["question_id"] for r in pool
})

require(len(question_ids) == 59, "Invalid question count")
require(len(rankings) == 177, "Invalid ranking count")

for config in CONFIGURATIONS:

    for qid in question_ids:

        rows = sorted(
            rankings[(config, qid)],
            key=lambda r: r["rank"]
        )

        require(
            [r["rank"] for r in rows] == [1, 2, 3],
            f"Invalid ranks: {config}, {qid}"
        )

        require(
            len({r["pair_id"] for r in rows}) == 3,
            "Duplicate ranked pair"
        )

        rankings[(config, qid)] = rows

print("=== INTEGRITY VALIDATION ===")
print("Questions: 59")
print("Configurations: 3")
print("Rankings: 177")
print("Ranking positions: 531")
print("Validated judgements: 524")
print("Human overrides: 26")
print("Validation: PASSED")


# ==================================================
# 4. METRIC FUNCTIONS
# ==================================================

def dcg(grades):

    return sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def calculate_metrics(grades, ideal_grades):

    precision = sum(
        grade >= THRESHOLD for grade in grades
    ) / TOP_K

    reciprocal_rank = next(
        (
            1 / rank
            for rank, grade in enumerate(
                grades, start=1
            )
            if grade >= THRESHOLD
        ),
        0.0
    )

    ideal_dcg = dcg(ideal_grades)

    ndcg = (
        dcg(grades) / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    mean_relevance = (
        sum(grades) / (TOP_K * MAX_GRADE)
    )

    result = {
        "precision_at_3": precision,
        "ndcg_at_3": ndcg,
        "mrr_at_3": reciprocal_rank,
        "mean_relevance_at_3": mean_relevance
    }

    require(
        all(0 <= v <= 1 + 1e-10 for v in result.values()),
        "Metric outside valid range"
    )

    return result


# ==================================================
# 5. EVALUATE EACH VARIANT
# ==================================================

def evaluate(variant, grades):

    # Common pooled ideal ranking for each question.
    question_pool = defaultdict(list)

    for pair_id, grade in grades.items():

        qid = pool_lookup[pair_id]["question_id"]
        question_pool[qid].append(grade)

    ideal_lookup = {
        qid: sorted(values, reverse=True)[:TOP_K]
        for qid, values in question_pool.items()
    }

    question_results = []
    summary = []

    for config in CONFIGURATIONS:

        config_rows = []

        for qid in question_ids:

            rows = rankings[(config, qid)]

            retrieved_grades = [
                grades[r["pair_id"]] for r in rows
            ]

            metrics = calculate_metrics(
                retrieved_grades,
                ideal_lookup[qid]
            )

            row = {
                "variant": variant,
                "configuration": config,
                "question_id": qid,
                "grade_rank_1": retrieved_grades[0],
                "grade_rank_2": retrieved_grades[1],
                "grade_rank_3": retrieved_grades[2],
                "ideal_grades": "|".join(
                    map(str, ideal_lookup[qid])
                ),
                **metrics
            }

            config_rows.append(row)
            question_results.append(row)

        summary.append({
            "variant": variant,
            "configuration": config,
            "questions": len(config_rows),
            **{
                metric: statistics.mean(
                    r[metric] for r in config_rows
                )
                for metric in METRICS
            },
            "grade_0_positions": sum(
                r[f"grade_rank_{rank}"] == 0
                for r in config_rows
                for rank in range(1, 4)
            ),
            "grade_1_positions": sum(
                r[f"grade_rank_{rank}"] == 1
                for r in config_rows
                for rank in range(1, 4)
            ),
            "grade_2_positions": sum(
                r[f"grade_rank_{rank}"] == 2
                for r in config_rows
                for rank in range(1, 4)
            ),
            "questions_with_direct_evidence": sum(
                r["precision_at_3"] > 0
                for r in config_rows
            )
        })

    return question_results, summary


primary_rows, primary_summary = evaluate(
    "LLM_ONLY", llm_grades
)

adjusted_rows, adjusted_summary = evaluate(
    "HUMAN_ADJUSTED", adjusted_grades
)

require(len(primary_rows) == 177, "Invalid primary results")
require(len(adjusted_rows) == 177, "Invalid adjusted results")


# ==================================================
# 6. COMPARE WITH BASELINE
# ==================================================

baseline = next(
    r for r in primary_summary
    if r["configuration"] == BASELINE
)

baseline_comparison = []

for row in primary_summary:

    result = {
        "configuration": row["configuration"],
        "baseline": BASELINE
    }

    for metric in METRICS:

        difference = row[metric] - baseline[metric]

        result[f"{metric}_absolute_change"] = difference

        result[f"{metric}_relative_change_pct"] = (
            100 * difference / baseline[metric]
            if baseline[metric] != 0 else None
        )

    baseline_comparison.append(result)


# ==================================================
# 7. HUMAN-ADJUSTED SENSITIVITY ANALYSIS
# ==================================================

sensitivity = []

for primary, adjusted in zip(
    primary_summary, adjusted_summary
):

    config = primary["configuration"]

    require(
        config == adjusted["configuration"],
        "Sensitivity configuration mismatch"
    )

    config_positions = [
        r for r in positions
        if r["configuration"] == config
    ]

    result = {
        "configuration": config,
        "human_override_positions": sum(
            pool_lookup[r["pair_id"]]["human_override"]
            is not None
            for r in config_positions
        ),
        "changed_grade_positions": sum(
            llm_grades[r["pair_id"]]
            != adjusted_grades[r["pair_id"]]
            for r in config_positions
        )
    }

    for metric in METRICS:

        result[f"{metric}_llm"] = primary[metric]
        result[f"{metric}_adjusted"] = adjusted[metric]

        result[f"{metric}_difference"] = (
            adjusted[metric] - primary[metric]
        )

    sensitivity.append(result)


# ==================================================
# 8. SAVE FINAL RESULTS
# ==================================================

require(
    not OUTPUT.exists(),
    f"Output already exists: {OUTPUT}"
)

OUTPUT.mkdir(parents=True)

save_csv(
    OUTPUT / "primary_summary.csv",
    primary_summary
)

save_csv(
    OUTPUT / "primary_question_results.csv",
    primary_rows
)

save_csv(
    OUTPUT / "human_adjusted_summary.csv",
    adjusted_summary
)

save_csv(
    OUTPUT / "human_adjusted_question_results.csv",
    adjusted_rows
)

save_csv(
    OUTPUT / "baseline_comparison.csv",
    baseline_comparison
)

save_csv(
    OUTPUT / "sensitivity_analysis.csv",
    sensitivity
)

save_csv(
    OUTPUT / "human_override_comparison.csv",
    override_records
)

evaluation_manifest = {
    "experiment": "E0_chunking_strategy_comparison",
    "completed_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "configurations": CONFIGURATIONS,
    "baseline": BASELINE,
    "questions": 59,
    "unique_relevance_pairs": 524,
    "ranking_positions": 531,
    "primary_evaluation": "LLM_ONLY",
    "sensitivity_evaluation": "HUMAN_ADJUSTED",
    "human_overrides": 26,
    "reused_judgements": 187,
    "fresh_llm_judgements": 337,
    "changed_human_grades": sum(
        r["changed"] for r in override_records
    ),
    "metrics": {
        "top_k": TOP_K,
        "strict_threshold": THRESHOLD,
        "maximum_relevance_grade": MAX_GRADE,
        "ndcg_gain": "2^relevance - 1",
        "ndcg_discount": "log2(rank + 1)",
        "ndcg_ideal": "common pooled top-3 per question",
        "zero_ideal_dcg": 0,
        "aggregation": "macro_average_over_59_questions"
    },
    "inputs": {
        str(path): file_hash(path)
        for path in [
            manifest_path,
            completion_path,
            pool_path,
            rankings_path,
            judgements_path,
            reused_path
        ]
    },
    "outputs": {
        path.name: file_hash(path)
        for path in sorted(OUTPUT.glob("*.csv"))
    },
    "limitations": [
        "Post-hoc supplementary experiment.",
        "Evaluation uses a reconstructed historical corpus subset.",
        "Pooled relevance judgements are not exhaustive.",
        "Historical human overrides are unevenly distributed.",
        "Fixed top-k results in different context token budgets.",
        "Actual overlap and chunk length differ across strategies."
    ],
    "all_validations_passed": True
}

save_json(
    OUTPUT / "evaluation_manifest.json",
    evaluation_manifest
)


# ==================================================
# 9. PRINT FINAL RESULTS
# ==================================================

def print_summary(title, rows):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    print(
        f"{'Config':<10}"
        f"{'P@3':>12}"
        f"{'nDCG@3':>12}"
        f"{'MRR@3':>12}"
        f"{'MR@3':>12}"
    )

    for row in rows:

        print(
            f"{row['configuration']:<10}"
            f"{row['precision_at_3']:>12.4f}"
            f"{row['ndcg_at_3']:>12.4f}"
            f"{row['mrr_at_3']:>12.4f}"
            f"{row['mean_relevance_at_3']:>12.4f}"
        )


print_summary(
    "PRIMARY EVALUATION — LLM-ONLY JUDGEMENTS",
    primary_summary
)

print_summary(
    "SENSITIVITY EVALUATION — HUMAN ADJUSTED",
    adjusted_summary
)

print("\n=== BEST CONFIGURATION BY METRIC ===")

for metric in METRICS:

    best_value = max(
        r[metric] for r in primary_summary
    )

    winners = [
        r["configuration"]
        for r in primary_summary
        if math.isclose(
            r[metric], best_value,
            rel_tol=1e-10,
            abs_tol=1e-12
        )
    ]

    print(
        f"{metric}: {', '.join(winners)} "
        f"({best_value:.4f})"
    )

print("\n=== HUMAN OVERRIDE ANALYSIS ===")

print("Human-audited pairs:", len(override_records))

print(
    "Grades changed:",
    sum(r["changed"] for r in override_records)
)

print(
    "Grades unchanged:",
    sum(not r["changed"] for r in override_records)
)

print("\n=== E0 EVALUATION COMPLETE ===")
print("Validation: PASSED")
print("Results saved to:", OUTPUT)
