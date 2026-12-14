import json
import csv
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path("data/experiments/E0_chunking")

QUESTIONS_PATH = Path(
    "data/evaluation_questions.json"
)

JUDGEMENTS_PATH = Path(
    "data/Evaluation/relevance_audit/sensitivity/"
    "human_adjusted_relevance_judgements.json"
)

ORIGINAL_CORPUS_PATH = Path(
    "data/website_chunks.json"
)

DOCUMENTS_PATH = ROOT / "source_documents.json"
CORPUS_MANIFEST_PATH = ROOT / "corpus_manifest.json"

OUTPUT_CSV = ROOT / "evidence_coverage.csv"
OUTPUT_SUMMARY = ROOT / "evidence_coverage_summary.json"
OUTPUT_MANIFEST = ROOT / "evidence_coverage_manifest.json"

RELEVANCE_THRESHOLD = 2
EXPECTED_QUESTIONS = 59
INCLUDED_EXPERIMENTS = {"E3a"}


# ==================================================
# UTILITIES
# ==================================================

def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# Prevent accidental overwriting
for path in [
    OUTPUT_CSV,
    OUTPUT_SUMMARY,
    OUTPUT_MANIFEST
]:
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}"
        )


# ==================================================
# LOAD INPUT FILES
# ==================================================

questions = load_json(QUESTIONS_PATH)
judgements = load_json(JUDGEMENTS_PATH)
documents = load_json(DOCUMENTS_PATH)
original_corpus = load_json(ORIGINAL_CORPUS_PATH)
corpus_manifest = load_json(CORPUS_MANIFEST_PATH)


# ==================================================
# VALIDATE INPUTS
# ==================================================

assert sha256_file(DOCUMENTS_PATH) == (
    corpus_manifest["source_documents_sha256"]
), "Frozen corpus hash mismatch"

assert sha256_file(ORIGINAL_CORPUS_PATH) == (
    corpus_manifest["original_corpus_sha256"]
), "Original corpus hash mismatch"

assert len(questions) == EXPECTED_QUESTIONS, (
    f"Expected {EXPECTED_QUESTIONS} questions, "
    f"found {len(questions)}"
)

question_ids = {
    q["question_id"] for q in questions
}

assert len(question_ids) == len(questions), (
    "Duplicate question identifiers"
)

original_chunk_ids = {
    c["chunk_id"] for c in original_corpus
}

retained_chunk_ids = {
    chunk_id
    for document in documents
    for chunk_id in document["original_chunk_ids"]
}

assert retained_chunk_ids.issubset(
    original_chunk_ids
), "Unknown retained chunk identifiers"

assert len(original_chunk_ids) == 5321
assert len(retained_chunk_ids) == 4427
assert len(documents) == 330


# ==================================================
# LOAD ORIGINAL RELEVANCE GRADES
# ==================================================

original_grades = {}

for question in questions:

    qid = question["question_id"]

    for chunk_id, grade in question.get(
        "relevance_scores", {}
    ).items():

        original_grades[(qid, chunk_id)] = int(grade)


# ==================================================
# LOAD ADJUSTED RELEVANCE JUDGEMENTS
# ==================================================

adjusted_records = defaultdict(list)
judgement_counts = Counter()
excluded_judgement_counts = Counter()

assert INCLUDED_EXPERIMENTS.issubset(
    judgements.keys()
), "Required experiment missing"

for experiment, records in judgements.items():

    if experiment not in INCLUDED_EXPERIMENTS:
        excluded_judgement_counts[experiment] = len(records)
        continue

    if not isinstance(records, list):
        raise ValueError(
            f"Unexpected judgement structure: {experiment}"
        )

    for record in records:

        qid = record["question_id"]
        chunk_id = record["chunk_id"]

        if qid not in question_ids:
            raise ValueError(
                f"Unknown question ID: {qid}"
            )

        adjusted_records[(qid, chunk_id)].append({
            "experiment": experiment,
            "grade": int(record["adjusted_grade"]),
            "audited": record.get("audited", False)
        })

        judgement_counts[experiment] += 1


# ==================================================
# MERGE RELEVANCE GRADES
# ==================================================

merged_grades = dict(original_grades)

grade_sources = {
    key: "original_reference"
    for key in original_grades
}

conflicts = []

for key, records in adjusted_records.items():

    # Prefer manually audited records
    audited = [
        r for r in records
        if r["audited"]
    ]

    selected = audited if audited else records

    grades = {
        r["grade"] for r in selected
    }

    # Do not silently resolve conflicting grades
    if len(grades) > 1:

        conflicts.append({
            "question_id": key[0],
            "chunk_id": key[1],
            "records": records
        })

        continue

    merged_grades[key] = next(iter(grades))

    grade_sources[key] = (
        "human_audited"
        if audited
        else "adjusted_unaudited"
    )


if conflicts:

    print("=== CONFLICTING RELEVANCE GRADES ===")

    for conflict in conflicts[:10]:
        print(json.dumps(conflict, indent=2))

    raise ValueError(
        f"{len(conflicts)} conflicting relevance "
        "judgements require investigation"
    )


# Validate relevance grades
assert all(
    0 <= grade <= 3
    for grade in merged_grades.values()
), "Unexpected relevance grade"


# Validate chunk identifiers
unknown_chunks = {
    chunk_id
    for _, chunk_id in merged_grades
    if chunk_id not in original_chunk_ids
}

if unknown_chunks:

    print("Unknown chunk identifiers:")

    for chunk_id in sorted(unknown_chunks)[:10]:
        print(chunk_id)

    raise ValueError(
        f"{len(unknown_chunks)} unknown chunk identifiers"
    )


# ==================================================
# GROUP RELEVANT EVIDENCE BY QUESTION
# ==================================================

relevant_by_question = defaultdict(set)

for (qid, chunk_id), grade in merged_grades.items():

    if grade >= RELEVANCE_THRESHOLD:

        relevant_by_question[qid].add(chunk_id)


# ==================================================
# CALCULATE EVIDENCE COVERAGE
# ==================================================

rows = []
status_counts = Counter()

for question in questions:

    qid = question["question_id"]

    relevant = relevant_by_question[qid]

    retained = relevant & retained_chunk_ids
    excluded = relevant - retained_chunk_ids

    total = len(relevant)

    if total == 0:

        coverage = None
        status = "UNKNOWN"

    else:

        coverage = len(retained) / total * 100

        if not retained:
            status = "LOST"

        elif not excluded:
            status = "FULL"

        else:
            status = "PARTIAL"

    reference_chunk = (
        question.get("reference_source") or {}
    ).get("chunk_id")

    reference_retained = (
        reference_chunk in retained_chunk_ids
        if reference_chunk
        else None
    )

    audited_relevant = {
        chunk_id
        for chunk_id in relevant
        if grade_sources[(qid, chunk_id)]
        == "human_audited"
    }

    status_counts[status] += 1

    rows.append({
        "question_id": qid,
        "question": question["question"],
        "question_type": question.get(
            "question_type", ""
        ),
        "known_relevant_chunks": total,
        "retained_relevant_chunks": len(retained),
        "excluded_relevant_chunks": len(excluded),
        "coverage_pct": (
            round(coverage, 2)
            if coverage is not None
            else None
        ),
        "coverage_status": status,
        "reference_chunk_retained": reference_retained,
        "human_audited_relevant_chunks": len(
            audited_relevant
        ),
        "retained_human_audited_relevant_chunks": len(
            audited_relevant & retained_chunk_ids
        ),
        "retained_chunk_ids": json.dumps(
            sorted(retained)
        ),
        "excluded_chunk_ids": json.dumps(
            sorted(excluded)
        )
    })


# ==================================================
# CALCULATE SUMMARY STATISTICS
# ==================================================

known_rows = [
    row for row in rows
    if row["coverage_pct"] is not None
]

total_relevant = sum(
    row["known_relevant_chunks"]
    for row in rows
)

total_retained = sum(
    row["retained_relevant_chunks"]
    for row in rows
)

total_excluded = sum(
    row["excluded_relevant_chunks"]
    for row in rows
)

summary = {
    "experiment": "E0_chunking_sensitivity",
    "relevance_threshold": RELEVANCE_THRESHOLD,
    "total_questions": len(questions),
    "original_unique_chunks": len(original_chunk_ids),
    "retained_original_chunks": len(retained_chunk_ids),
    "accepted_sources": len(documents),

    "coverage_status": {
        status: status_counts[status]
        for status in [
            "FULL",
            "PARTIAL",
            "LOST",
            "UNKNOWN"
        ]
    },

    "questions_with_known_retained_evidence": (
        status_counts["FULL"]
        + status_counts["PARTIAL"]
    ),

    "total_known_relevant_question_chunk_pairs": (
        total_relevant
    ),

    "retained_relevant_question_chunk_pairs": (
        total_retained
    ),

    "excluded_relevant_question_chunk_pairs": (
        total_excluded
    ),

    "micro_evidence_coverage_pct": (
        round(100 * total_retained / total_relevant, 2)
        if total_relevant
        else None
    ),

    "macro_evidence_coverage_pct": (
        round(
            sum(
                100 * row["retained_relevant_chunks"]
                / row["known_relevant_chunks"]
                for row in known_rows
            ) / len(known_rows),
            2
        )
        if known_rows
        else None
    ),

    "reference_chunks_retained": sum(
        row["reference_chunk_retained"] is True
        for row in rows
    ),

    "reference_chunks_excluded": sum(
        row["reference_chunk_retained"] is False
        for row in rows
    ),

    "questions_requiring_review": [
        row["question_id"]
        for row in rows
        if (
            row["coverage_status"] in [
                "LOST", "UNKNOWN"
            ]
            or row["reference_chunk_retained"] is False
        )
    ],

    "judgement_counts_by_experiment": dict(
        judgement_counts
    ),

    "included_experiments": sorted(
        INCLUDED_EXPERIMENTS
    ),

    "excluded_judgement_counts_by_experiment": dict(
        excluded_judgement_counts
    ),

    "merged_judgement_counts_by_provenance": dict(
        Counter(grade_sources.values())
    ),

    "conflicting_adjusted_grades": len(conflicts)
}


# ==================================================
# SAVE RESULTS
# ==================================================

with OUTPUT_CSV.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


with OUTPUT_SUMMARY.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==================================================
# SAVE REPRODUCIBILITY MANIFEST
# ==================================================

manifest = {
    "experiment": "E0_chunking_sensitivity",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "relevance_threshold": RELEVANCE_THRESHOLD,

    "inputs": {
        str(path): sha256_file(path)
        for path in [
            QUESTIONS_PATH,
            JUDGEMENTS_PATH,
            ORIGINAL_CORPUS_PATH,
            DOCUMENTS_PATH,
            CORPUS_MANIFEST_PATH
        ]
    },

    "outputs": {
        str(path): sha256_file(path)
        for path in [
            OUTPUT_CSV,
            OUTPUT_SUMMARY
        ]
    },

    "judgement_policy": [
        "Include E3a relevance judgements only.",
        "Exclude E3b because it uses a separate question set.",
        "Combine original and adjusted relevance grades.",
        "Prefer manually audited adjusted grades.",
        "Use unaudited adjusted grades when no audited "
        "adjusted grade is available.",
        "Adjusted grades override original grades.",
        "Deduplicate by question ID and chunk ID.",
        "Reject conflicting selected adjusted grades.",
        "Apply strict relevance threshold of 2."
    ],

    "limitations": [
        "Existing relevance judgements are not exhaustive.",
        "Coverage represents known judged evidence.",
        "Unaudited grades are not human-verified.",
        "Historical chunk retention does not guarantee "
        "retrieval under alternative chunking configurations."
    ]
}


with OUTPUT_MANIFEST.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        manifest,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==================================================
# PRINT RESULTS
# ==================================================

print("=== E0 EVIDENCE COVERAGE COMPLETE ===")

print(json.dumps(
    summary,
    indent=2,
    ensure_ascii=False
))

print("\n=== QUESTIONS REQUIRING REVIEW ===")

for row in rows:

    if row["question_id"] in (
        summary["questions_requiring_review"]
    ):

        print(
            row["question_id"],
            row["coverage_status"],
            "Reference retained:",
            row["reference_chunk_retained"]
        )

        print(row["question"])

print("\nOutput directory:", ROOT)
