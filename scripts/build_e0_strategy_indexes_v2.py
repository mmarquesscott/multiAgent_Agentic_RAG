import json
import hashlib
import math
import time
import logging

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

from src.domain.document_chunk import DocumentChunk
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.chroma_vector_store import ChromaVectorStore


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(
    "data/experiments/E0_chunking_strategies_v2"
)

PREVIOUS_ROOT = Path("data/experiments/E0_chunking_strategies")

CONFIGURATIONS = {
    "E0-C6": 4030,
    "E0-C7": 3292
}

COLLECTION_NAME = "nihr_rag"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

BATCH_SIZE = 20
MAX_RETRIES = 3
VALIDATION_BATCH_SIZE = 500

ORIGINAL_DB = Path("data/chroma_db").resolve()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(message)s"
)


# ==================================================
# UTILITIES
# ==================================================

def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data, max_retries=10):

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    for attempt in range(max_retries):

        try:
            temporary.replace(path)
            return

        except PermissionError:

            if attempt == max_retries - 1:
                raise

            wait_seconds = min(
                0.5 * (2 ** attempt),
                5
            )

            print(
                f"\nTemporary file lock: {path.name}. "
                f"Retrying in {wait_seconds}s..."
            )

            time.sleep(wait_seconds)

def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def directory_size(path):
    return sum(
        file.stat().st_size
        for file in path.rglob("*")
        if file.is_file()
    )


def valid_embedding(embedding):

    return (
        embedding is not None
        and len(embedding) == EMBEDDING_DIMENSIONS
        and all(math.isfinite(v) for v in embedding)
        and any(v != 0 for v in embedding)
    )


# ==================================================
# VALIDATE EXPERIMENT INPUTS
# ==================================================

completion = load_json(
    ROOT / "generation_completion.json"
)

assert completion["all_validations_passed"]

assert completion["completed_configurations"] == 2

assert completion["total_unique_chunks"] == 7322

assert sha256_file(
    ROOT / "experiment_manifest.json"
) == completion["experiment_manifest_sha256"]

assert sha256_file(
    ROOT / "evaluation_questions.json"
) == completion["frozen_questions_sha256"]

experiment_manifest = load_json(
    ROOT / "experiment_manifest.json"
)

settings = experiment_manifest["retrieval_settings"]

assert settings["embedding_model"] == EMBEDDING_MODEL
assert experiment_manifest["identity"]["embedding_dimensions"] == EMBEDDING_DIMENSIONS
assert settings["distance_metric"] == "cosine"


# ==================================================
# VALIDATE ALL CORPORA BEFORE API CALLS
# ==================================================

for config_id, expected_count in CONFIGURATIONS.items():

    config_dir = ROOT / config_id

    chunks_path = config_dir / "website_chunks.json"

    stats = load_json(
        config_dir / "corpus_statistics.json"
    )

    assert sha256_file(chunks_path) == (
        stats["corpus_sha256"]
    ), f"Corpus hash mismatch: {config_id}"

    records = load_json(chunks_path)

    assert len(records) == expected_count

    assert len({
        record["chunk_id"]
        for record in records
    }) == expected_count

    db_path = (
        config_dir / "chroma_db"
    ).resolve()

    if (
        db_path == ORIGINAL_DB
        or ORIGINAL_DB in db_path.parents
        or db_path in ORIGINAL_DB.parents
    ):
        raise RuntimeError(
            "Unsafe persistence directory"
        )

    print(
        f"{config_id}: corpus integrity PASSED"
    )


# ==================================================
# INITIALISE EMBEDDING GENERATOR
# ==================================================

embedding_generator = EmbeddingGenerator(
    model=EMBEDDING_MODEL
)


# ==================================================
# EMBEDDING GENERATION WITH RETRIES
# ==================================================

def generate_valid_embeddings(texts):

    for attempt in range(1, MAX_RETRIES + 1):

        embeddings = (
            embedding_generator
            .generate_embeddings_batch(
                texts,
                batch_size=BATCH_SIZE
            )
        )

        if (
            len(embeddings) == len(texts)
            and all(
                valid_embedding(e)
                for e in embeddings
            )
        ):
            return embeddings

        print(
            f"Invalid embedding batch. "
            f"Attempt {attempt}/{MAX_RETRIES}"
        )

        if attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)

    raise RuntimeError(
        "Embedding generation failed after retries."
    )


# ==================================================
# VALIDATE STORED INDEX
# ==================================================

def validate_index(collection, records):

    expected = {
        record["chunk_id"]: record
        for record in records
    }

    seen = set()

    count = collection.count()

    if count != len(expected):
        raise ValueError(
            f"Index count mismatch: "
            f"{count} != {len(expected)}"
        )

    for offset in range(
        0,
        count,
        VALIDATION_BATCH_SIZE
    ):

        result = collection.get(
            limit=VALIDATION_BATCH_SIZE,
            offset=offset,
            include=[
                "documents",
                "metadatas",
                "embeddings"
            ]
        )

        for i, chunk_id in enumerate(result["ids"]):

            if chunk_id not in expected:
                raise ValueError(
                    f"Unexpected ID: {chunk_id}"
                )

            if chunk_id in seen:
                raise ValueError(
                    f"Duplicate ID: {chunk_id}"
                )

            record = expected[chunk_id]

            if result["documents"][i] != record["content"]:
                raise ValueError(
                    f"Content mismatch: {chunk_id}"
                )

            metadata = result["metadatas"][i]

            if metadata["source"] != record["source"]:
                raise ValueError(
                    f"Source mismatch: {chunk_id}"
                )

            if metadata["token_count"] != (
                record["metadata"]["token_count"]
            ):
                raise ValueError(
                    f"Token count mismatch: {chunk_id}"
                )

            if metadata["chunk_index"] != record["chunk_index"]:
                raise ValueError(
                    f"Chunk index mismatch: {chunk_id}"
                )

            if metadata["char_count"] != len(record["content"]):
                raise ValueError(
                    f"Character count mismatch: {chunk_id}"
                )

            if not valid_embedding(
                result["embeddings"][i]
            ):
                raise ValueError(
                    f"Invalid embedding: {chunk_id}"
                )

            seen.add(chunk_id)

    if seen != set(expected):
        raise ValueError(
            "Indexed identifiers do not match corpus"
        )

    return {
        "expected_chunks": len(expected),
        "indexed_chunks": count,
        "matching_identifiers": len(seen),
        "content_mismatches": 0,
        "metadata_mismatches": 0,
        "invalid_embeddings": 0,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "validation_status": "PASSED"
    }


# ==================================================
# BUILD EACH ISOLATED INDEX
# ==================================================

index_summaries = []

for config_id, expected_count in CONFIGURATIONS.items():

    print("\n" + "=" * 70)
    print("INDEXING:", config_id)

    config_dir = ROOT / config_id

    chunks_path = config_dir / "website_chunks.json"
    db_path = config_dir / "chroma_db"

    manifest_path = config_dir / "index_manifest.json"
    progress_path = config_dir / "index_progress.json"

    records = load_json(chunks_path)

    corpus_hash = sha256_file(chunks_path)

    if config_id == "E0-C6":
        old_dir = PREVIOUS_ROOT / config_id
        assert sha256_file(old_dir / "website_chunks.json") == corpus_hash
        old_manifest_path = old_dir / "index_manifest.json"
        old_manifest = load_json(old_manifest_path)
        old_completion = load_json(PREVIOUS_ROOT / "indexing_completion.json")
        assert old_completion["all_validations_passed"]
        assert old_manifest in old_completion["indexes"]
        assert old_manifest["validation"]["validation_status"] == "PASSED"
        # Reuse the original index in place; no copying or rebuilding.
        db_path = old_dir / "chroma_db"
        manifest_path = old_manifest_path
        assert db_path.is_dir()


    identity = {
        "configuration": config_id,
        "corpus_sha256": corpus_hash,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "collection_name": COLLECTION_NAME,
        "distance_metric": "cosine",
        "batch_size": BATCH_SIZE,
        "embedding_generator_sha256": sha256_file(
            Path("src/embeddings/embedding_generator.py")
        ),
        "vector_store_sha256": sha256_file(
            Path("src/vectorstore/chroma_vector_store.py")
        ),
        "chromadb_version": version("chromadb"),
        "openai_version": version("openai")
    }

    # Protect completed and interrupted indexes

    if manifest_path.exists():

        if not db_path.exists():
            raise RuntimeError(
                f"Completed index directory missing: {config_id}"
            )

        manifest = load_json(manifest_path)

        if manifest["identity"] != identity:
            raise RuntimeError(
                f"Completed index configuration mismatch: "
                f"{config_id}"
            )

    elif progress_path.exists():

        progress = load_json(progress_path)

        if progress["identity"] != identity:
            raise RuntimeError(
                f"Interrupted index configuration mismatch: "
                f"{config_id}"
            )

    elif db_path.exists():

        raise RuntimeError(
            f"Unrecognised existing index: {db_path}"
        )

    else:

        progress = {
            "identity": identity,
            "started_at": utc_now(),
            "embedding_seconds": 0.0,
            "insertion_seconds": 0.0,
            "completed_batches": 0,
            "resume_count": 0
        }

        save_json(progress_path, progress)

    # Initialise the isolated Chroma collection

    vector_store = ChromaVectorStore(
        collection_name=COLLECTION_NAME,
        persist_directory=str(db_path)
    )

    collection = vector_store.collection

    metric = (collection.metadata or {}).get(
        "hnsw:space"
    )

    if metric != "cosine":
        raise RuntimeError(
            f"Unexpected distance metric: {metric}"
        )

    # Validate and skip completed indexes

    if manifest_path.exists():

        validation = validate_index(
            collection,
            records
        )

        print("Existing completed index verified.")

        if config_id == "E0-C6":
            manifest = dict(manifest)
            manifest["reuse_provenance"] = {
                "original_manifest_path": str(manifest_path),
                "original_manifest_sha256": sha256_file(manifest_path),
                "revalidated_at": utc_now(),
                "revalidation": validation
            }
            save_json(config_dir / "index_manifest.json", manifest)
        index_summaries.append(manifest)

        continue

    # Identify previously stored chunks

    progress = load_json(progress_path)

    existing_ids = set(
        collection.get(include=[])["ids"]
    )

    expected_ids = {
        record["chunk_id"]
        for record in records
    }

    if not existing_ids.issubset(expected_ids):
        raise RuntimeError(
            "Unexpected identifiers in partial index"
        )

    pending = [
        record for record in records
        if record["chunk_id"] not in existing_ids
    ]

    if existing_ids:

        progress["resume_count"] += 1

        save_json(progress_path, progress)

    print("Expected chunks:", expected_count)
    print("Already indexed:", len(existing_ids))
    print("Pending chunks:", len(pending))

    session_started = time.perf_counter()

    # ==============================================
    # PROCESS EMBEDDING BATCHES
    # ==============================================

    for start in range(
        0,
        len(pending),
        BATCH_SIZE
    ):

        batch = pending[
            start:start + BATCH_SIZE
        ]

        texts = [
            record["content"]
            for record in batch
        ]

        chunks = [
            DocumentChunk(
                content=record["content"],
                chunk_id=record["chunk_id"],
                source=record["source"],
                page_number=record.get("page_number"),
                chunk_index=record["chunk_index"],
                metadata=record["metadata"]
            )
            for record in batch
        ]

        embedding_started = time.perf_counter()

        embeddings = generate_valid_embeddings(
            texts
        )

        progress["embedding_seconds"] += (
            time.perf_counter() - embedding_started
        )

        insertion_started = time.perf_counter()

        added = vector_store.add_chunks(
            chunks,
            embeddings
        )

        progress["insertion_seconds"] += (
            time.perf_counter() - insertion_started
        )

        if added != len(batch):
            raise RuntimeError(
                f"Incomplete batch insertion: "
                f"{added}/{len(batch)}"
            )

        progress["completed_batches"] += 1

        progress["indexed_chunks"] = collection.count()

        progress["updated_at"] = utc_now()

        save_json(progress_path, progress)

        indexed = progress["indexed_chunks"]

        print(
            f"\r{config_id}: "
            f"{indexed}/{expected_count} "
            f"({100 * indexed / expected_count:.1f}%)",
            end="",
            flush=True
        )

    print()

    # ==============================================
    # FINAL INDEX VALIDATION
    # ==============================================

    validation_started = time.perf_counter()

    validation = validate_index(
        collection,
        records
    )

    validation_seconds = (
        time.perf_counter() - validation_started
    )

    storage_bytes = directory_size(db_path)

    manifest = {
        "identity": identity,
        "started_at": progress["started_at"],
        "completed_at": utc_now(),
        "persistence_directory": str(db_path),
        "indexed_chunks": collection.count(),
        "estimated_embedding_tokens": sum(
            record["metadata"]["token_count"]
            for record in records
        ),
        "embedding_seconds": round(
            progress["embedding_seconds"], 3
        ),
        "insertion_seconds": round(
            progress["insertion_seconds"], 3
        ),
        "embedding_and_insertion_seconds": round(
            progress["embedding_seconds"]
            + progress["insertion_seconds"], 3
        ),
        "validation_seconds": round(
            validation_seconds, 3
        ),
        "final_session_seconds": round(
            time.perf_counter() - session_started, 3
        ),
        "index_size_bytes": storage_bytes,
        "index_size_mib": round(
            storage_bytes / (1024 ** 2), 3
        ),
        "completed_batches": progress["completed_batches"],
        "resume_count": progress["resume_count"],
        "validation": validation
    }

    save_json(manifest_path, manifest)

    index_summaries.append(manifest)

    print("Indexed chunks:", collection.count())
    print("Index size MiB:", manifest["index_size_mib"])
    print("Embedding seconds:", manifest["embedding_seconds"])
    print("Insertion seconds:", manifest["insertion_seconds"])
    print("Validation:", validation["validation_status"])


# ==================================================
# EXPERIMENT COMPLETION
# ==================================================

assert len(index_summaries) == 2

assert sum(
    index["indexed_chunks"]
    for index in index_summaries
) == 7322

assert all(
    index["validation"]["validation_status"] == "PASSED"
    for index in index_summaries
)

summary = {
    "experiment": "E0_chunking_strategy_comparison",
    "completed_at": utc_now(),
    "completed_configurations": len(index_summaries),
    "total_indexed_chunks": sum(
        index["indexed_chunks"]
        for index in index_summaries
    ),
    "total_estimated_embedding_tokens": sum(
        index["estimated_embedding_tokens"]
        for index in index_summaries
    ),
    "total_index_size_mib": round(
        sum(
            index["index_size_bytes"]
            for index in index_summaries
        ) / (1024 ** 2), 3
    ),
    "all_validations_passed": True,
    "revision": 2,
    "generation_manifest_sha256": sha256_file(ROOT / "experiment_manifest.json"),
    "indexes": index_summaries
}

save_json(
    ROOT / "indexing_completion.json",
    summary
)

print("\n" + "=" * 70)
print("=== E0 STRATEGY INDEXING COMPLETE ===")
print("Completed configurations:", len(index_summaries))
print("Total indexed chunks:", summary["total_indexed_chunks"])
print("Total index size MiB:", summary["total_index_size_mib"])
print("All validations passed:", summary["all_validations_passed"])
