import json
import hashlib
import math
import time
import subprocess
import statistics
import logging

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

from src.domain.document_chunk import DocumentChunk

from src.retrieval.langchain_chroma_retriever import (
    LangChainChromaRetriever
)

from src.retrieval.langchain_bm25_retriever import (
    BM25LangChainRetriever
)

from src.retrieval.hybrid_retriever import (
    HybridRetriever
)

from scripts.calculate_fusion_scores import (
    calculate_fusion_for_all_questions
)


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(
    "data/experiments/E0_chunking_strategies_v2"
)

CONFIGURATIONS = {
    "E0-C7": 3292
}

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "nihr_rag"

CANDIDATE_K = 20
TOP_K = 3

ALPHA = 0.6
BETA = 0.4

EXPECTED_QUESTIONS = 59

logging.basicConfig(level=logging.WARNING)


# ==================================================
# UTILITIES
# ==================================================

def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    for attempt in range(10):

        try:
            temporary.replace(path)
            return

        except PermissionError:

            if attempt == 9:
                raise

            time.sleep(
                min(0.5 * 2 ** attempt, 5)
            )


def git_command(*args):

    return subprocess.check_output(
        ["git", *args],
        text=True
    ).strip()


# ==================================================
# VERIFY FROZEN EXPERIMENT
# ==================================================

generation = load_json(
    ROOT / "generation_completion.json"
)

indexing = load_json(
    ROOT / "indexing_completion.json"
)

assert generation["all_validations_passed"]
assert indexing["all_validations_passed"]

assert indexing["total_indexed_chunks"] == 7322

assert sha256_file(
    ROOT / "experiment_manifest.json"
) == generation["experiment_manifest_sha256"]

questions_path = ROOT / "evaluation_questions.json"

assert sha256_file(
    questions_path
) == generation["frozen_questions_sha256"]

questions = load_json(questions_path)

if isinstance(questions, dict):
    questions = questions["questions"]

assert len(questions) == EXPECTED_QUESTIONS

question_ids = {
    q["question_id"] for q in questions
}

assert len(question_ids) == EXPECTED_QUESTIONS


# ==================================================
# VERIFY RETRIEVAL SOURCE CODE
# ==================================================

source_files = [
    "src/retrieval/hybrid_retriever.py",
    "src/retrieval/langchain_bm25_retriever.py",
    "src/retrieval/langchain_chroma_retriever.py",
    "scripts/calculate_fusion_scores.py"
]

source_hashes = {}

for filename in source_files:

    path = Path(filename)

    source_hashes[filename] = sha256_file(path)

    changes = git_command(
        "diff", "HEAD", "--", filename
    )

    if changes:

        raise RuntimeError(
            f"Uncommitted retrieval changes: {filename}"
        )


# ==================================================
# RETRIEVAL CONFIGURATION MANIFEST
# ==================================================


BASELINE_ROOT = Path(
    "data/experiments/E0_chunking/configurations"
)
baseline_manifest_path = (
    BASELINE_ROOT / "retrieval_manifest.json"
)
baseline_manifest = load_json(
    baseline_manifest_path
)
baseline_identity = baseline_manifest["identity"]
strategy_manifest = load_json(
    ROOT / "experiment_manifest.json"
)
assert strategy_manifest["retrieval_settings"] == (
    baseline_identity["retrieval_settings"]
), "Retrieval settings differ from baseline"
assert strategy_manifest["retrieval_settings"] == (
    strategy_manifest["identity"]["retrieval_settings"]
), "Inconsistent strategy manifest settings"
assert sha256_file(questions_path) == (
    baseline_identity["questions_sha256"]
), "Evaluation questions differ from baseline"
assert source_hashes == (
    baseline_identity["source_hashes"]
), "Retrieval source code differs from baseline"
for package, expected_version in (
    baseline_identity["package_versions"].items()
):
    assert version(package) == expected_version, (
        f"Package version mismatch: {package}"
    )
baseline_completion = load_json(
    BASELINE_ROOT / "retrieval_completion.json"
)
assert baseline_completion["all_validations_passed"]
assert sha256_file(baseline_manifest_path) == (
    baseline_completion["retrieval_manifest_sha256"]
)
assert generation["completed_configurations"] == 2
assert generation["total_unique_chunks"] == 7322
assert indexing["completed_configurations"] == 2
print("Baseline retrieval compatibility: PASSED")

OLD = Path("data/experiments/E0_chunking_strategies")
old_manifest_path = OLD / "retrieval_manifest.json"
old_identity = load_json(old_manifest_path)["identity"]
old_completion = load_json(OLD / "retrieval_completion.json")
assert old_completion["all_validations_passed"]
old_hash = sha256_file(old_manifest_path)
assert old_completion["retrieval_manifest_sha256"] == old_hash
for key in ("retrieval_settings", "source_hashes", "package_versions", "questions_sha256"):
    assert old_identity[key] == baseline_identity[key], key
assert indexing["generation_manifest_sha256"] == generation["experiment_manifest_sha256"]
c6_index = next(i for i in indexing["indexes"] if i["identity"]["configuration"] == "E0-C6")
assert c6_index["reuse_provenance"]["revalidation"]["validation_status"] == "PASSED"
c6_dir = OLD / "E0-C6"
c6_corpus = ROOT / "E0-C6" / "website_chunks.json"
assert sha256_file(c6_corpus) == sha256_file(c6_dir / "website_chunks.json") == c6_index["identity"]["corpus_sha256"]
c6_path = c6_dir / "retrieval_results.json"
c6_summary = load_json(c6_dir / "retrieval_summary.json")
assert c6_summary == next(x for x in old_completion["configurations"] if x["configuration"] == "E0-C6")
assert c6_summary["results_sha256"] == sha256_file(c6_path)
assert c6_summary["manifest_sha256"] == old_hash
assert c6_summary["validation_status"] == "PASSED"
c6_records = load_json(c6_path)
assert len(c6_records) == 59
assert {r["question_id"] for r in c6_records} == question_ids
q_lookup = {q["question_id"]: q["question"] for q in questions}
c6_lookup = {r["chunk_id"]: r for r in load_json(c6_corpus)}
for r in c6_records:
    assert r["configuration"] == "E0-C6"
    assert r["question"] == q_lookup[r["question_id"]]
    assert r["manifest_sha256"] == old_hash
    assert r["corpus_sha256"] == sha256_file(c6_corpus)
    assert len(r["top_candidates"]) == 3
    assert len({c["chunk_id"] for c in r["top_candidates"]}) == 3
    for c in r["all_candidates"] + r["top_candidates"]:
        original = c6_lookup[c["chunk_id"]]
        assert c["content"] == original["content"]
        assert c["source"] == original["source"]
        assert c["content_sha256"] == hashlib.sha256(c["content"].encode("utf-8")).hexdigest()
print("C6 retrieval reuse: PASSED")

manifest_path = ROOT / "retrieval_manifest.json"

identity = {
    "revision": 2,
    "reused_c6_manifest_sha256": old_hash,
    "reused_c6_results_sha256": sha256_file(c6_path),
    "experiment": "E0_chunking_strategy_comparison",
    "baseline_retrieval_manifest_sha256": sha256_file(
        baseline_manifest_path
    ),
    "experiment_manifest_sha256": sha256_file(
        ROOT / "experiment_manifest.json"
    ),
    "indexing_completion_sha256": sha256_file(
        ROOT / "indexing_completion.json"
    ),
    "questions_sha256": sha256_file(questions_path),
    "historical_candidates_sha256": sha256_file(
        Path("data/retrieval_candidates.json")
    ),
    "git_commit": git_command("rev-parse", "HEAD"),
    "source_hashes": source_hashes,
    "package_versions": {
        package: version(package)
        for package in [
            "chromadb",
            "langchain-chroma",
            "langchain-openai",
            "langchain-community",
            "rank-bm25",
            "numpy"
        ]
    },
    "retrieval_settings": {
        "embedding_model": EMBEDDING_MODEL,
        "distance_metric": "cosine",
        "dense_score_transformation": "1/(1+distance)",
        "dense_normalisation": "candidate_minmax",
        "bm25_algorithm": "BM25Okapi",
        "bm25_tokenisation": r"re.findall(r'\b\w+\b', text.lower())",
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "bm25_epsilon": 0.25,
        "bm25_normalisation": "candidate_minmax",
        "stopword_removal": False,
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "dense_weight": ALPHA,
        "bm25_weight": BETA,
        "semantic_normalisation": False,
        "tie_breaking": "ascending_chunk_id"
    },
    "historical_verification": {
        "dense_candidates": 1180,
        "matching_dense_scores": 1180,
        "bm25_candidates": 1180,
        "matching_bm25_identifiers": 1180,
        "matching_bm25_scores": 1180,
        "exact_bm25_questions": 59,
        "whitespace_matching_identifiers": 678,
        "whitespace_matching_scores": 40
    },
    "manifest_correction": (
        "The original E0 manifest specified whitespace "
        "tokenisation. Historical score reproduction "
        "confirmed lowercase regex tokenisation and "
        "min-max normalised reciprocal dense distance. "
        "The original manifest is preserved."
    )
}

if manifest_path.exists():

    manifest = load_json(manifest_path)

    if manifest["identity"] != identity:

        raise RuntimeError(
            "Retrieval configuration has changed."
        )

else:

    save_json(
        manifest_path,
        {
            "created_at": utc_now(),
            "identity": identity
        }
    )

manifest_hash = sha256_file(manifest_path)


# ==================================================
# VALIDATE CANDIDATES
# ==================================================

def validate_candidates(candidates, lookup):

    ids = [
        c["chunk_id"] for c in candidates
    ]

    assert len(ids) == len(set(ids))

    dense_count = 0
    sparse_count = 0
    intersection_count = 0

    dense_scores = []
    sparse_scores = []

    for candidate in candidates:

        chunk_id = candidate["chunk_id"]

        assert chunk_id in lookup

        assert (
            candidate["document"]
            == lookup[chunk_id]["content"]
        )

        dense = candidate["retrieved_by_dense"]
        sparse = candidate["retrieved_by_bm25"]

        assert dense or sparse

        vector_score = candidate["vector_score"]
        bm25_score = candidate["bm25_score"]

        for score in [vector_score, bm25_score]:

            assert math.isfinite(score)
            assert -1e-9 <= score <= 1 + 1e-9

        if dense:

            dense_count += 1

            distance = candidate["metadata"]["distance"]

            assert math.isfinite(distance)

            assert -1e-6 <= distance <= 2 + 1e-6

            dense_scores.append(
                (distance, vector_score)
            )

        else:

            assert vector_score == 0.0

        if sparse:

            sparse_count += 1
            sparse_scores.append(bm25_score)

        else:

            assert bm25_score == 0.0

        if dense and sparse:

            intersection_count += 1

    assert dense_count == CANDIDATE_K
    assert sparse_count == CANDIDATE_K

    assert len(candidates) == (
        dense_count
        + sparse_count
        - intersection_count
    )

    # Independently verify dense score transformation

    transformed = [
        1.0 / (1.0 + distance)
        for distance, _ in dense_scores
    ]

    minimum = min(transformed)
    maximum = max(transformed)

    for (_, observed), raw in zip(
        dense_scores, transformed
    ):

        expected = (
            (raw - minimum) / (maximum - minimum)
            if maximum != minimum
            else 1.0
        )

        assert math.isclose(
            observed,
            expected,
            rel_tol=1e-6,
            abs_tol=1e-6
        )

    return {
        "dense_candidates": dense_count,
        "bm25_candidates": sparse_count,
        "unique_candidates": len(candidates),
        "candidate_intersection": intersection_count
    }


# ==================================================
# EXECUTE RETRIEVAL
# ==================================================

# Preserve original C6 records and manifest identity byte-for-byte.
import shutil
for name in ("retrieval_results.json", "retrieval_summary.json"):
    target = ROOT / "E0-C6" / name
    if target.exists():
        assert sha256_file(target) == sha256_file(c6_dir / name)
    else:
        shutil.copy2(c6_dir / name, target)
    assert sha256_file(target) == sha256_file(c6_dir / name)
summaries = [c6_summary]

for config_id, expected_count in CONFIGURATIONS.items():

    print("\n" + "=" * 70)
    print("RETRIEVAL:", config_id)

    config_dir = ROOT / config_id

    corpus_path = config_dir / "website_chunks.json"

    index_manifest_path = (
        config_dir / "index_manifest.json"
    )

    index_manifest = load_json(index_manifest_path)

    assert (
        index_manifest["validation"]["validation_status"]
        == "PASSED"
    )

    assert sha256_file(corpus_path) == (
        index_manifest["identity"]["corpus_sha256"]
    )

    records = load_json(corpus_path)

    lookup = {
        r["chunk_id"]: r
        for r in records
    }

    assert len(records) == expected_count
    assert len(lookup) == expected_count

    chunks = [
        DocumentChunk(
            content=r["content"],
            chunk_id=r["chunk_id"],
            source=r["source"],
            page_number=r.get("page_number"),
            chunk_index=r["chunk_index"],
            metadata=r["metadata"]
        )
        for r in records
    ]

    db_path = config_dir / "chroma_db"

    assert db_path.is_dir()

    # Initialise isolated retrievers

    dense_retriever = LangChainChromaRetriever(
        collection_name=COLLECTION_NAME,
        persist_directory=str(db_path),
        embedding_model=EMBEDDING_MODEL,
        k=CANDIDATE_K,
        search_type="similarity"
    )

    sparse_retriever = BM25LangChainRetriever(
        chunks=chunks,
        top_k=CANDIDATE_K,
        remove_stop_words=False
    )

    vectorizer = sparse_retriever.retriever.vectorizer

    assert vectorizer.corpus_size == expected_count
    assert vectorizer.k1 == 1.5
    assert vectorizer.b == 0.75
    assert vectorizer.epsilon == 0.25

    assert sparse_retriever._tokenize_query(
        "NIHR non-commercial research."
    ) == [
        "nihr", "non", "commercial", "research"
    ]

    retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        dense_weight=ALPHA,
        sparse_weight=BETA,
        candidate_k=CANDIDATE_K,
        top_k=TOP_K
    )

    print("Corpus size:", vectorizer.corpus_size)
    print("BM25 average document length:", vectorizer.avgdl)

    # Independent question-level checkpoints

    results_dir = config_dir / "retrieval_questions"

    results_dir.mkdir(exist_ok=True)

    results = []

    for position, item in enumerate(
        questions, start=1
    ):

        question_id = item["question_id"]
        question = item["question"]

        checkpoint = (
            results_dir / f"{question_id}.json"
        )

        if checkpoint.exists():

            result = load_json(checkpoint)

            assert result["manifest_sha256"] == manifest_hash

            assert result["corpus_sha256"] == (
                index_manifest["identity"]["corpus_sha256"]
            )

            assert result["question_id"] == question_id
            assert result["question"] == question
            assert result["configuration"] == config_id

            assert len(result["top_candidates"]) == TOP_K

            results.append(result)

            print(
                f"[{position}/59] "
                f"{question_id}: already completed"
            )

            continue

        # ------------------------------------------
        # Candidate retrieval
        # ------------------------------------------

        started = time.perf_counter()

        candidates = retriever.retrieve_candidates(
            question
        )

        retrieval_seconds = (
            time.perf_counter() - started
        )

        counts = validate_candidates(
            candidates,
            lookup
        )

        formatted = []

        for candidate in candidates:

            chunk_id = candidate["chunk_id"]

            formatted.append({
                "chunk_id": chunk_id,
                "distance": candidate["metadata"].get(
                    "distance"
                ),
                "vector_score": candidate["vector_score"],
                "bm25_score": candidate["bm25_score"],
                "retrieved_by_dense": candidate[
                    "retrieved_by_dense"
                ],
                "retrieved_by_bm25": candidate[
                    "retrieved_by_bm25"
                ],
                "relevance": None
            })

        # ------------------------------------------
        # Reuse original E1 fusion function
        # ------------------------------------------

        fusion_started = time.perf_counter()

        ranked = calculate_fusion_for_all_questions(
            [
                {
                    "question_id": question_id,
                    "candidates": formatted
                }
            ],
            alpha=ALPHA,
            top_k=TOP_K
        )[0]

        fusion_seconds = (
            time.perf_counter() - fusion_started
        )

        top_candidates = ranked["top_candidates"]

        assert len(top_candidates) == TOP_K

        # Add content and context measurements

        for candidate in ranked["all_candidates"]:

            record = lookup[candidate["chunk_id"]]

            candidate.update({
                "content": record["content"],
                "source": record["source"],
                "token_count": record["metadata"]["token_count"],
                "character_count": len(record["content"]),
                "content_sha256": hashlib.sha256(
                    record["content"].encode("utf-8")
                ).hexdigest()
            })

        context_tokens = sum(
            c["token_count"]
            for c in top_candidates
        )

        context_characters = sum(
            c["character_count"]
            for c in top_candidates
        )

        unique_sources = len({
            c["source"]
            for c in top_candidates
        })

        result = {
            "configuration": config_id,
            "question_id": question_id,
            "question": question,
            "manifest_sha256": manifest_hash,
            "corpus_sha256": index_manifest[
                "identity"
            ]["corpus_sha256"],
            "retrieval_seconds": retrieval_seconds,
            "fusion_seconds": fusion_seconds,
            "candidate_counts": counts,
            "retrieved_context_tokens": context_tokens,
            "retrieved_context_characters": context_characters,
            "retrieved_unique_sources": unique_sources,
            "top_candidates": top_candidates,
            "all_candidates": ranked["all_candidates"]
        }

        save_json(checkpoint, result)

        results.append(result)

        print(
            f"[{position}/59] {question_id}: "
            f"{counts['unique_candidates']} candidates, "
            f"{context_tokens} context tokens, "
            f"{retrieval_seconds:.3f}s"
        )

    # ==================================================
    # CONFIGURATION RESULTS
    # ==================================================

    assert len(results) == EXPECTED_QUESTIONS

    assert {
        r["question_id"] for r in results
    } == question_ids

    results_path = (
        config_dir / "retrieval_results.json"
    )

    save_json(results_path, results)

    latencies = [
        r["retrieval_seconds"]
        for r in results
    ]

    summary = {
        "configuration": config_id,
        "questions": len(results),
        "indexed_chunks": expected_count,
        "bm25_average_document_length": vectorizer.avgdl,
        "mean_retrieval_seconds": round(
            statistics.mean(latencies), 4
        ),
        "median_retrieval_seconds": round(
            statistics.median(latencies), 4
        ),
        "sd_retrieval_seconds": round(
            statistics.stdev(latencies), 4
        ),
        "mean_fusion_seconds": round(
            statistics.mean(
                r["fusion_seconds"]
                for r in results
            ), 6
        ),
        "mean_unique_candidates": round(
            statistics.mean(
                r["candidate_counts"]["unique_candidates"]
                for r in results
            ), 4
        ),
        "mean_candidate_intersection": round(
            statistics.mean(
                r["candidate_counts"]["candidate_intersection"]
                for r in results
            ), 4
        ),
        "mean_context_tokens": round(
            statistics.mean(
                r["retrieved_context_tokens"]
                for r in results
            ), 4
        ),
        "mean_context_characters": round(
            statistics.mean(
                r["retrieved_context_characters"]
                for r in results
            ), 4
        ),
        "mean_unique_sources": round(
            statistics.mean(
                r["retrieved_unique_sources"]
                for r in results
            ), 4
        ),
        "top_k_positions": sum(
            len(r["top_candidates"])
            for r in results
        ),
        "results_sha256": sha256_file(results_path),
        "manifest_sha256": manifest_hash,
        "validation_status": "PASSED"
    }

    save_json(
        config_dir / "retrieval_summary.json",
        summary
    )

    summaries.append(summary)

    print(json.dumps(summary, indent=2))


# ==================================================
# EXPERIMENT COMPLETION
# ==================================================

assert len(summaries) == 2

assert sum(
    s["questions"] for s in summaries
) == 118

assert sum(
    s["top_k_positions"] for s in summaries
) == 354

completion = {
    "revision": 2,
    "reused_configurations": ["E0-C6"],
    "new_configurations": ["E0-C7"],
    "c6_original_manifest_sha256": old_hash,
    "experiment": "E0_chunking_strategy_comparison",
    "completed_at": utc_now(),
    "completed_configurations": len(summaries),
    "total_question_configuration_pairs": 118,
    "total_top_k_positions": 354,
    "retrieval_manifest_sha256": manifest_hash,
    "all_validations_passed": True,
    "configurations": summaries
}

save_json(
    ROOT / "retrieval_completion.json",
    completion
)

print("\n" + "=" * 70)
print("=== E0 STRATEGY RETRIEVAL COMPLETE ===")
print("Completed configurations: 2")
print("Question-configuration pairs: 118")
print("Top-k positions: 354")
print("All validations passed: True")