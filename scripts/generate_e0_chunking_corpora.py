import json
import csv
import hashlib
import statistics
import time
import re

from pathlib import Path
from datetime import datetime, timezone

from src.chunking.chunker import TextChunker


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path("data/experiments/E0_chunking")

DOCUMENTS_PATH = ROOT / "source_documents.json"
CORPUS_MANIFEST_PATH = ROOT / "corpus_manifest.json"

QUESTIONS_PATH = Path("data/evaluation_questions.json")
CHUNKER_PATH = Path("src/chunking/chunker.py")

OUTPUT = ROOT / "configurations"

CONFIGURATIONS = {
    "E0-C1": {
        "chunk_size": 250,
        "chunk_overlap": 50
    },
    "E0-C2": {
        "chunk_size": 500,
        "chunk_overlap": 100
    },
    "E0-C3": {
        "chunk_size": 750,
        "chunk_overlap": 150
    },
    "E0-C4": {
        "chunk_size": 1000,
        "chunk_overlap": 200
    },
    "E0-C5": {
        "chunk_size": 500,
        "chunk_overlap": 0
    }
}

BASELINE = "E0-C2"

RETRIEVAL_SETTINGS = {
    "embedding_model": "text-embedding-3-small",
    "embedding_dimensions": 1536,
    "distance_metric": "cosine",
    "dense_candidate_k": 20,
    "bm25_candidate_k": 20,
    "bm25_k1": 1.5,
    "bm25_b": 0.75,
    "bm25_epsilon": 0.25,
    "bm25_tokenisation": "whitespace",
    "stopword_removal": False,
    "dense_weight": 0.6,
    "bm25_weight": 0.4,
    "final_top_k": 3,
    "relevance_threshold": 2,
    "semantic_normalisation": False
}


# ==================================================
# UTILITIES
# ==================================================

def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def canonicalise(text):
    return re.sub(
        r"\s+",
        " ",
        text.strip().lower()
    )


def content_hash(text):
    return hashlib.sha256(
        canonicalise(text).encode("utf-8")
    ).hexdigest()


def describe(values):
    return {
        "minimum": min(values),
        "maximum": max(values),
        "mean": round(
            statistics.mean(values), 2
        ),
        "median": statistics.median(values),
        "standard_deviation": round(
            statistics.pstdev(values), 2
        ),
        "total": sum(values)
    }


# ==================================================
# VALIDATE FROZEN INPUTS
# ==================================================

documents = load_json(DOCUMENTS_PATH)
corpus_manifest = load_json(CORPUS_MANIFEST_PATH)
questions = load_json(QUESTIONS_PATH)

assert sha256_file(DOCUMENTS_PATH) == (
    corpus_manifest["source_documents_sha256"]
), "Frozen corpus hash mismatch"

assert sha256_file(CHUNKER_PATH) == (
    corpus_manifest["chunker_sha256"]
), "Chunker implementation has changed"

assert len(documents) == 330

assert sum(
    len(d["content"]) for d in documents
) == 1614479

assert len(questions) == 59

assert len({
    q["question_id"] for q in questions
}) == 59

assert len({
    d["source"] for d in documents
}) == 330

if OUTPUT.exists():
    raise FileExistsError(
        f"Configuration directory already exists: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)


# ==================================================
# FREEZE EXPERIMENT DESIGN
# ==================================================

experiment_manifest = {
    "experiment": "E0_chunking_sensitivity",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "experiment_type": "supplementary_post_hoc",
    "baseline": BASELINE,
    "chunking_strategy": "fixed",
    "chunking_unit": "characters",
    "source_documents": len(documents),
    "source_characters": sum(
        len(d["content"]) for d in documents
    ),
    "evaluation_questions": len(questions),
    "question_configuration_combinations": (
        len(questions) * len(CONFIGURATIONS)
    ),
    "configurations": CONFIGURATIONS,
    "retrieval_settings": RETRIEVAL_SETTINGS,
    "inputs": {
        str(path): sha256_file(path)
        for path in [
            DOCUMENTS_PATH,
            CORPUS_MANIFEST_PATH,
            QUESTIONS_PATH,
            CHUNKER_PATH
        ]
    },
    "deduplication": {
        "scope": "global",
        "algorithm": "SHA256",
        "canonicalisation": (
            "strip, lowercase, collapse whitespace"
        ),
        "retention_policy": "first occurrence"
    },
    "limitations": [
        "The source corpus is a reconstructed subset "
        "of the historical retrieval corpus.",
        "E0-C2 is a newly generated baseline and "
        "is not identical to the original E1 index.",
        "E0-C5 disables both overlap and "
        "sentence-boundary adjustment.",
        "Fixed top-k retrieval produces different "
        "context token budgets across configurations.",
        "Original reference answers are preserved; "
        "Q0027 requires a separate documented review."
    ]
}

save_json(
    OUTPUT / "experiment_manifest.json",
    experiment_manifest
)

# Freeze the original question set for E0
save_json(
    OUTPUT / "evaluation_questions.json",
    questions
)


# ==================================================
# GENERATE ALTERNATIVE CORPORA
# ==================================================

summary_rows = []

for config_id, config in CONFIGURATIONS.items():

    print("\n" + "=" * 70)
    print("CONFIGURATION:", config_id)
    print("Chunk size:", config["chunk_size"])
    print("Overlap:", config["chunk_overlap"])

    started = time.perf_counter()

    config_dir = OUTPUT / config_id
    config_dir.mkdir()

    chunker = TextChunker(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"]
    )

    chunks = []
    seen_hashes = set()

    generated_count = 0
    duplicate_count = 0

    for document in documents:

        source = document["source"]

        generated = chunker.chunk_by_fixed_size(
            document["content"],
            source
        )

        for chunk in generated:

            generated_count += 1

            text = chunk.content

            if not text.strip():
                raise ValueError(
                    f"Empty chunk: {source}"
                )

            if len(text) > config["chunk_size"]:
                raise ValueError(
                    f"Chunk exceeds configured size: {source}"
                )

            hash_value = content_hash(text)

            if hash_value in seen_hashes:

                duplicate_count += 1
                continue

            seen_hashes.add(hash_value)

            chunk_id = (
                f"{source}_h_{hash_value[:16]}"
            )

            metadata = dict(chunk.metadata)

            metadata.update({
                "content_hash": hash_value,
                "content_hash_short": hash_value[:16],
                "configuration": config_id,
                "chunk_size": config["chunk_size"],
                "chunk_overlap": config["chunk_overlap"],
                "chunking_method": "fixed",
                "document_id": document["document_id"],
                "token_count": chunker.count_tokens(text)
            })

            chunks.append({
                "chunk_id": chunk_id,
                "content": text,
                "source": source,
                "page_number": None,
                "chunk_index": chunk.chunk_index,
                "metadata": metadata
            })

    # ==============================================
    # VALIDATE GENERATED CORPUS
    # ==============================================

    assert chunks, "Empty generated corpus"

    assert len(chunks) == len({
        c["chunk_id"] for c in chunks
    }), "Duplicate chunk identifiers"

    assert len(chunks) == len(seen_hashes)

    assert generated_count == (
        len(chunks) + duplicate_count
    )

    character_lengths = [
        len(c["content"])
        for c in chunks
    ]

    token_lengths = [
        c["metadata"]["token_count"]
        for c in chunks
    ]

    assert max(character_lengths) <= (
        config["chunk_size"]
    )

    assert min(token_lengths) > 0

    character_stats = describe(
        character_lengths
    )

    token_stats = describe(
        token_lengths
    )

    duration = time.perf_counter() - started

    retained_sources = len({
        c["source"] for c in chunks
    })

    # ==============================================
    # SAVE GENERATED CHUNKS
    # ==============================================

    chunks_path = config_dir / "website_chunks.json"

    save_json(chunks_path, chunks)

    stats = {
        "configuration": config_id,
        "baseline": config_id == BASELINE,
        "chunk_size": config["chunk_size"],
        "chunk_overlap": config["chunk_overlap"],
        "overlap_pct": round(
            100 * config["chunk_overlap"]
            / config["chunk_size"], 2
        ),
        "input_sources": len(documents),
        "retained_sources": retained_sources,
        "generated_chunks": generated_count,
        "duplicate_chunks_removed": duplicate_count,
        "unique_chunks": len(chunks),
        "duplication_rate_pct": round(
            100 * duplicate_count
            / generated_count, 2
        ),
        "character_statistics": character_stats,
        "token_statistics": token_stats,
        "mean_window_utilisation_pct": round(
            100 * statistics.mean(character_lengths)
            / config["chunk_size"], 2
        ),
        "chunks_shorter_than_100_characters": sum(
            length < 100
            for length in character_lengths
        ),
        "estimated_embedding_tokens": sum(
            token_lengths
        ),
        "generation_duration_seconds": round(
            duration, 3
        ),
        "corpus_file_bytes": chunks_path.stat().st_size,
        "corpus_sha256": sha256_file(chunks_path),
        "source_documents_sha256": sha256_file(
            DOCUMENTS_PATH
        ),
        "validation_status": "PASSED"
    }

    save_json(
        config_dir / "corpus_statistics.json",
        stats
    )

    summary_rows.append({
        "configuration": config_id,
        "chunk_size": config["chunk_size"],
        "chunk_overlap": config["chunk_overlap"],
        "overlap_pct": stats["overlap_pct"],
        "input_sources": len(documents),
        "retained_sources": retained_sources,
        "generated_chunks": generated_count,
        "duplicate_chunks_removed": duplicate_count,
        "unique_chunks": len(chunks),
        "duplication_rate_pct": (
            stats["duplication_rate_pct"]
        ),
        "mean_characters": character_stats["mean"],
        "median_characters": character_stats["median"],
        "sd_characters": (
            character_stats["standard_deviation"]
        ),
        "mean_tokens": token_stats["mean"],
        "median_tokens": token_stats["median"],
        "sd_tokens": (
            token_stats["standard_deviation"]
        ),
        "total_tokens": token_stats["total"],
        "window_utilisation_pct": (
            stats["mean_window_utilisation_pct"]
        ),
        "short_chunks": (
            stats["chunks_shorter_than_100_characters"]
        ),
        "generation_seconds": round(duration, 3),
        "validation_status": "PASSED"
    })

    print("Generated chunks:", generated_count)
    print("Duplicates removed:", duplicate_count)
    print("Unique chunks:", len(chunks))
    print("Retained sources:", retained_sources)
    print("Mean characters:", character_stats["mean"])
    print("Mean tokens:", token_stats["mean"])
    print("Total tokens:", token_stats["total"])
    print("Validation: PASSED")


# ==================================================
# SAVE COMPARATIVE SUMMARY
# ==================================================

summary_path = OUTPUT / "chunking_summary.csv"

with summary_path.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ==================================================
# SAVE COMPLETION RECORD
# ==================================================

completion = {
    "experiment": "E0_chunking_sensitivity",
    "completed_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "expected_configurations": len(CONFIGURATIONS),
    "completed_configurations": len(summary_rows),
    "all_validations_passed": True,
    "total_unique_chunks": sum(
        row["unique_chunks"]
        for row in summary_rows
    ),
    "total_estimated_embedding_tokens": sum(
        row["total_tokens"]
        for row in summary_rows
    ),
    "summary_sha256": sha256_file(summary_path),
    "experiment_manifest_sha256": sha256_file(
        OUTPUT / "experiment_manifest.json"
    ),
    "frozen_questions_sha256": sha256_file(
        OUTPUT / "evaluation_questions.json"
    )
}

save_json(
    OUTPUT / "generation_completion.json",
    completion
)

print("\n" + "=" * 70)
print("=== E0 CHUNK GENERATION COMPLETE ===")

print(json.dumps(
    completion,
    indent=2
))

print("\nOutput directory:", OUTPUT)