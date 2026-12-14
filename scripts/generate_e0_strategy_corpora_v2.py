import hashlib
import json
import math
import re
import sqlite3
import shutil
import statistics
import time

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import tiktoken

from src.embeddings.embedding_generator import EmbeddingGenerator


# ==================================================
# CONFIGURATION
# ==================================================

SOURCE_ROOT = Path("data/experiments/E0_chunking")
BASELINE_ROOT = SOURCE_ROOT / "configurations"

PREVIOUS_OUTPUT = Path(
    "data/experiments/E0_chunking_strategies"
)

OUTPUT = Path(
    "data/experiments/E0_chunking_strategies_v2"
)

DOCUMENTS_PATH = SOURCE_ROOT / "source_documents.json"
QUESTIONS_PATH = BASELINE_ROOT / "evaluation_questions.json"

EXPECTED_CORPUS_HASH = (
    "051d64b9599fab0bcfde43d7eaf138a7ec78fb4c0404d7043c0cdb861dca91fc"
)

EXPECTED_QUESTIONS_HASH = (
    "c8ed30672f5550df01522cfb2fd7888d2b33f56dbb8ae1612a458c1e46263429"
)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
ENCODING_NAME = "cl100k_base"

TOKEN_SIZE = 100
TOKEN_OVERLAP = 20

SEMANTIC_MIN = 50
SEMANTIC_TARGET = 100
SEMANTIC_MAX = 150
SEMANTIC_OVERLAP = 20

SEGMENT_MAX = 50
BOUNDARY_SEARCH_MIN = 70
BOUNDARY_SEARCH_MAX = 130

BATCH_SIZE = 20
MAX_RETRIES = 3

encoding = tiktoken.get_encoding(ENCODING_NAME)


# ==================================================
# UTILITIES
# ==================================================

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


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

    temporary.replace(path)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(text):
    canonical = re.sub(r"\s+", " ", text.strip().lower())
    return sha256_text(canonical)


def count_tokens(text):
    return len(encoding.encode_ordinary(text))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def describe(values):
    return {
        "minimum": min(values),
        "maximum": max(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "standard_deviation": round(
            statistics.pstdev(values), 2
        ),
        "total": sum(values)
    }


# ==================================================
# TOKEN-BASED CHUNKING
# ==================================================

def token_windows(text, size, overlap):

    assert 0 <= overlap < size

    tokens = encoding.encode_ordinary(text)

    # Preserve UTF-8 character boundaries.
    # Individual tokens may contain partial characters.

    token_bytes = [
        encoding.decode_single_token_bytes(t)
        for t in tokens
    ]

    raw = b"".join(token_bytes)

    assert raw.decode("utf-8") == text

    offsets = [0]

    for value in token_bytes:
        offsets.append(offsets[-1] + len(value))

    def valid_boundary(index):
        offset = offsets[index]

        return (
            offset == len(raw)
            or raw[offset] & 0xC0 != 0x80
        )

    start = 0

    while start < len(tokens):

        end = min(start + size, len(tokens))

        while end > start and not valid_boundary(end):
            end -= 1

        if end <= start:
            raise RuntimeError("Invalid token boundary")

        chunk = raw[
            offsets[start]:offsets[end]
        ].decode("utf-8").strip()

        # Retokenisation after trimming can change the count.
        while count_tokens(chunk) > size:

            end -= 1

            while end > start and not valid_boundary(end):
                end -= 1

            if end <= start:
                raise RuntimeError("Cannot enforce token limit")

            chunk = raw[
                offsets[start]:offsets[end]
            ].decode("utf-8").strip()

        if chunk:
            yield chunk

        if end == len(tokens):
            break

        next_start = max(start + 1, end - overlap)

        while (
            next_start < end
            and not valid_boundary(next_start)
        ):
            next_start += 1

        start = next_start


# ==================================================
# SEMANTIC SEGMENTATION
# ==================================================

def create_segments(text):

    # Punctuation-based segmentation.
    # Paragraph boundaries are unavailable in this corpus.

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip()
    ]

    segments = []

    for sentence in sentences:

        if count_tokens(sentence) <= SEGMENT_MAX:
            segments.append(sentence)

        else:
            segments.extend(
                token_windows(
                    sentence,
                    size=SEGMENT_MAX,
                    overlap=0
                )
            )

    assert segments
    assert all(
        0 < count_tokens(s) <= SEGMENT_MAX
        for s in segments
    )

    # Recover exact source offsets without altering
    # the original segment texts.

    spans = []
    cursor = 0

    for segment in segments:

        start = text.find(segment, cursor)

        assert start >= cursor, (
            "Segment not found in original source"
        )

        gap = text[cursor:start]

        assert not gap.strip(), (
            "Non-whitespace content omitted between segments"
        )

        end = start + len(segment)

        assert text[start:end] == segment

        spans.append((start, end))

        cursor = end

    assert not text[cursor:].strip(), (
        "Uncovered source content"
    )

    assert len(spans) == len(segments)

    return {
        "source_text": text,
        "segments": segments,
        "spans": spans
    }


# ==================================================
# SEMANTIC EMBEDDING CACHE
# ==================================================

def initialise_cache():

    connection = sqlite3.connect(
        OUTPUT / "semantic_embedding_cache.sqlite"
    )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            cache_key TEXT PRIMARY KEY,
            vector BLOB NOT NULL
        )
    """)

    connection.commit()

    return connection


def embedding_key(text):
    return sha256_text(
        EMBEDDING_MODEL + "\0" + text
    )


def valid_embedding(vector):

    return (
        vector is not None
        and len(vector) == EMBEDDING_DIMENSIONS
        and all(math.isfinite(v) for v in vector)
        and any(v != 0 for v in vector)
    )


def populate_embedding_cache(connection, segments):

    unique = {
        embedding_key(s): s
        for s in segments
    }

    existing = {
        row[0]
        for row in connection.execute(
            "SELECT cache_key FROM embeddings"
        )
    }

    pending = [
        (key, text)
        for key, text in unique.items()
        if key not in existing
    ]

    print("Unique semantic segments:", len(unique))
    print("Cached embeddings:", len(unique) - len(pending))
    print("Pending embeddings:", len(pending))

    if not pending:
        return

    generator = EmbeddingGenerator(
        model=EMBEDDING_MODEL
    )

    for start in range(0, len(pending), BATCH_SIZE):

        batch = pending[start:start + BATCH_SIZE]

        texts = [text for _, text in batch]

        for attempt in range(1, MAX_RETRIES + 1):

            vectors = generator.generate_embeddings_batch(
                texts,
                batch_size=BATCH_SIZE
            )

            if (
                len(vectors) == len(batch)
                and all(valid_embedding(v) for v in vectors)
            ):
                break

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Semantic embedding generation failed"
                )

            time.sleep(2 ** attempt)

        connection.executemany(
            """
            INSERT INTO embeddings(cache_key, vector)
            VALUES (?, ?)
            """,
            [
                (
                    key,
                    np.asarray(
                        vector,
                        dtype="<f4"
                    ).tobytes()
                )
                for (key, _), vector in zip(batch, vectors)
            ]
        )

        connection.commit()

        completed = min(
            start + BATCH_SIZE,
            len(pending)
        )

        print(
            f"\rSemantic embeddings: "
            f"{completed}/{len(pending)}",
            end="",
            flush=True
        )

    print()


def get_embedding(connection, text):

    row = connection.execute(
        "SELECT vector FROM embeddings WHERE cache_key = ?",
        (embedding_key(text),)
    ).fetchone()

    if row is None:
        raise RuntimeError("Missing semantic embedding")

    vector = np.frombuffer(row[0], dtype="<f4")

    assert len(vector) == EMBEDDING_DIMENSIONS
    assert np.all(np.isfinite(vector))

    norm = np.linalg.norm(vector)

    assert norm > 0

    return vector / norm


# ==================================================
# SEMANTIC CHUNKING
# ==================================================

def semantic_chunks(segmented_document, connection):

    segments = segmented_document["segments"]
    spans = segmented_document["spans"]
    original = segmented_document["source_text"]

    def source_slice(start, end):

        assert 0 <= start < end <= len(spans)

        char_start = spans[start][0]
        char_end = spans[end - 1][1]

        assert 0 <= char_start < char_end <= len(original)

        return original[char_start:char_end].strip()

    covered_until = 0

    vectors = [
        get_embedding(connection, s)
        for s in segments
    ]

    similarities = [
        float(np.dot(vectors[i], vectors[i + 1]))
        for i in range(len(vectors) - 1)
    ]

    start = 0

    while start < len(segments):

        feasible = []
        preferred = []

        for end in range(start + 1, len(segments) + 1):

            text = source_slice(start, end)
            tokens = count_tokens(text)

            if tokens > SEMANTIC_MAX:
                break

            feasible.append((end, tokens))

            if (
                BOUNDARY_SEARCH_MIN <= tokens
                <= BOUNDARY_SEARCH_MAX
                and end < len(segments)
            ):
                preferred.append((end, tokens))

        if not feasible:
            raise RuntimeError("No feasible semantic chunk")

        # Preserve the remaining document if it fits
        # within the maximum chunk size.

        if feasible[-1][0] == len(segments):

            end = len(segments)

        elif preferred:

            # Lowest adjacent cosine similarity indicates
            # the strongest candidate semantic boundary.
            # Target size and position break ties.

            end, _ = min(
                preferred,
                key=lambda item: (
                    similarities[item[0] - 1],
                    abs(item[1] - SEMANTIC_TARGET),
                    item[0]
                )
            )

        else:

            eligible = [
                item for item in feasible
                if item[1] >= SEMANTIC_MIN
            ]

            end, _ = min(
                eligible or feasible,
                key=lambda item: (
                    abs(item[1] - SEMANTIC_TARGET),
                    item[0]
                )
            )

        text = source_slice(start, end)

        assert 0 < count_tokens(text) <= SEMANTIC_MAX

        assert start <= covered_until
        assert end > covered_until

        assert text in original

        covered_until = end

        yield text

        if end == len(segments):
            break

        # Retain complete segments for overlap,
        # without exceeding the overlap token budget.

        next_start = end

        while next_start > start + 1:

            candidate = source_slice(
                next_start - 1, end
            )

            if count_tokens(candidate) > SEMANTIC_OVERLAP:
                break

            next_start -= 1

        assert next_start > start

        start = next_start

    assert covered_until == len(segments), (
        "Incomplete semantic chunk coverage"
    )


# ==================================================
# CORPUS GENERATION AND DEDUPLICATION
# ==================================================

def generate_corpus(
    config_id,
    documents,
    chunk_function,
    method,
    size,
    overlap,
    maximum
):

    started = time.perf_counter()

    config_dir = OUTPUT / config_id
    config_dir.mkdir(exist_ok=True)

    chunks = []
    seen_hashes = set()

    generated_count = 0
    duplicate_count = 0

    for document in documents:

        generated = list(chunk_function(document))

        assert generated, document["source"]

        for index, text in enumerate(generated):

            generated_count += 1

            text = text.strip()

            assert text in document["content"], (
                f"Source text mismatch: {document['source']}"
            )

            tokens = count_tokens(text)

            assert 0 < tokens <= maximum

            hash_value = content_hash(text)

            if hash_value in seen_hashes:
                duplicate_count += 1
                continue

            seen_hashes.add(hash_value)

            source = document["source"]

            chunks.append({
                "chunk_id": f"{source}_h_{hash_value[:16]}",
                "content": text,
                "source": source,
                "page_number": None,
                "chunk_index": index,
                "metadata": {
                    "content_hash": hash_value,
                    "content_hash_short": hash_value[:16],
                    "configuration": config_id,
                    "chunk_size": size,
                    "chunk_overlap": overlap,
                    "chunking_method": method,
                    "chunking_unit": "tokens",
                    "document_id": document["document_id"],
                    "token_count": tokens
                }
            })

    assert chunks

    assert len(chunks) == len({
        c["chunk_id"] for c in chunks
    })

    assert len(chunks) == len(seen_hashes)

    assert generated_count == len(chunks) + duplicate_count

    character_lengths = [
        len(c["content"]) for c in chunks
    ]

    token_lengths = [
        c["metadata"]["token_count"] for c in chunks
    ]

    chunks_path = config_dir / "website_chunks.json"

    save_json(chunks_path, chunks)

    stats = {
        "configuration": config_id,
        "baseline": False,
        "chunking_method": method,
        "chunking_unit": "tokens",
        "chunk_size": size,
        "chunk_overlap": overlap,
        "overlap_pct": 100 * overlap / size,
        "input_sources": len(documents),
        "retained_sources": len({
            c["source"] for c in chunks
        }),
        "generated_chunks": generated_count,
        "duplicate_chunks_removed": duplicate_count,
        "unique_chunks": len(chunks),
        "duplication_rate_pct": round(
            100 * duplicate_count / generated_count, 2
        ),
        "character_statistics": describe(character_lengths),
        "token_statistics": describe(token_lengths),
        "chunks_below_50_tokens": sum(
            n < 50 for n in token_lengths
        ),
        "chunks_above_100_tokens": sum(
            n > 100 for n in token_lengths
        ),
        "estimated_embedding_tokens": sum(token_lengths),
        "generation_duration_seconds": round(
            time.perf_counter() - started, 3
        ),
        "corpus_file_bytes": chunks_path.stat().st_size,
        "corpus_sha256": sha256_file(chunks_path),
        "source_documents_sha256": sha256_file(DOCUMENTS_PATH),
        "validation_status": "PASSED"
    }

    save_json(
        config_dir / "corpus_statistics.json",
        stats
    )

    print("\n", config_id)
    print(json.dumps(stats, indent=2))

    return stats


# ==================================================
# MAIN
# ==================================================

def main():

    assert sha256_file(DOCUMENTS_PATH) == EXPECTED_CORPUS_HASH

    assert sha256_file(QUESTIONS_PATH) == EXPECTED_QUESTIONS_HASH

    documents = load_json(DOCUMENTS_PATH)
    questions = load_json(QUESTIONS_PATH)

    assert len(documents) == 330
    assert len(questions) == 59

    assert sum(
        len(d["content"]) for d in documents
    ) == 1614479

    OUTPUT.mkdir(parents=True, exist_ok=True)

    completion_path = OUTPUT / "generation_completion.json"

    if completion_path.exists():
        raise RuntimeError(
            "Completed experiment already exists. "
            "Existing results will not be overwritten."
        )

    baseline_dir = BASELINE_ROOT / "E0-C2"

    baseline = load_json(
        baseline_dir / "corpus_statistics.json"
    )

    assert baseline["unique_chunks"] == 4427

    assert sha256_file(
        baseline_dir / "website_chunks.json"
    ) == baseline["corpus_sha256"]

    original_retrieval = load_json(
        BASELINE_ROOT / "retrieval_manifest.json"
    )

    previous_manifest_path = (
        PREVIOUS_OUTPUT / "experiment_manifest.json"
    )

    previous_manifest = load_json(previous_manifest_path)
    previous_identity = previous_manifest["identity"]

    assert previous_identity["embedding_model"] == EMBEDDING_MODEL
    assert previous_identity["embedding_dimensions"] == EMBEDDING_DIMENSIONS
    assert previous_identity["encoding"] == ENCODING_NAME

    assert previous_identity["source_documents_sha256"] == (
        EXPECTED_CORPUS_HASH
    )

    assert previous_identity["questions_sha256"] == (
        EXPECTED_QUESTIONS_HASH
    )

    assert previous_identity["embedding_generator_sha256"] == (
        sha256_file(
            Path("src/embeddings/embedding_generator.py")
        )
    )

    identity = {
        "revision": 2,
        "previous_experiment_manifest_sha256": sha256_file(
            previous_manifest_path
        ),
        "previous_cache_sha256": sha256_file(
            PREVIOUS_OUTPUT / "semantic_embedding_cache.sqlite"
        ),
        "correction": (
            "Exact source-offset slicing replaces "
            "space-joined semantic segment assembly."
        ),
        "previous_c7_validation": {
            "total_chunks": 3293,
            "source_text_mismatches": 294,
            "status": "INVALIDATED"
        },
        "experiment": "E0_chunking_strategy_comparison",
        "experiment_type": "supplementary_post_hoc",
        "baseline": "E0-C2",
        "source_documents_sha256": EXPECTED_CORPUS_HASH,
        "questions_sha256": EXPECTED_QUESTIONS_HASH,
        "source_documents": 330,
        "evaluation_questions": 59,
        "script_sha256": sha256_file(Path(__file__)),
        "embedding_generator_sha256": sha256_file(
            Path("src/embeddings/embedding_generator.py")
        ),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "encoding": ENCODING_NAME,
        "packages": {
            package: version(package)
            for package in [
                "tiktoken",
                "numpy",
                "openai"
            ]
        },
        "configurations": {
            "E0-C2": {
                "method": "character_based",
                "chunk_size": 500,
                "chunk_overlap": 100,
                "corpus_sha256": baseline["corpus_sha256"]
            },
            "E0-C6": {
                "method": "token_based",
                "chunk_size": TOKEN_SIZE,
                "chunk_overlap": TOKEN_OVERLAP
            },
            "E0-C7": {
                "method": "embedding_based_semantic",
                "minimum_tokens": SEMANTIC_MIN,
                "assembly": "exact_source_character_offsets",
                "target_tokens": SEMANTIC_TARGET,
                "maximum_tokens": SEMANTIC_MAX,
                "maximum_overlap_tokens": SEMANTIC_OVERLAP,
                "maximum_segment_tokens": SEGMENT_MAX,
                "boundary_search_min": BOUNDARY_SEARCH_MIN,
                "boundary_search_max": BOUNDARY_SEARCH_MAX,
                "boundary_selection": (
                    "minimum adjacent cosine similarity "
                    "within preferred token range"
                )
            }
        },
        "retrieval_settings": original_retrieval[
            "identity"
        ]["retrieval_settings"],
        "deduplication": {
            "scope": "global",
            "algorithm": "SHA256",
            "canonicalisation": (
                "strip, lowercase, collapse whitespace"
            ),
            "retention_policy": "first occurrence"
        },
        "limitations": [
            "Reconstructed source corpus lacks paragraph boundaries.",
            "Sentence detection is punctuation-based.",
            "Oversized sentences require token subdivision.",
            "Semantic overlap varies with segment length.",
            "Semantic minimum and target sizes are soft constraints.",
            "Token budgets are not identical across strategies.",
            "Only one parameter configuration per new strategy.",
            "Original reference answers are preserved."
        ]
    }

    manifest_path = OUTPUT / "experiment_manifest.json"

    if manifest_path.exists():

        previous = load_json(manifest_path)

        if previous["identity"] != identity:
            raise RuntimeError(
                "Experiment identity changed. "
                "Do not reuse the existing cache."
            )

    else:

        save_json(
            manifest_path,
            {
                "created_at": utc_now(),
                "identity": identity,
                "retrieval_settings": identity["retrieval_settings"]
            }
        )

    # Preserve the exact frozen question file.

    (OUTPUT / "evaluation_questions.json").write_bytes(
        QUESTIONS_PATH.read_bytes()
    )

    print("Frozen input validation: PASSED")

    # ----------------------------------------------
    # C6: TOKEN-BASED
    # ----------------------------------------------

    previous_c6 = PREVIOUS_OUTPUT / "E0-C6"

    c6 = load_json(
        previous_c6 / "corpus_statistics.json"
    )

    assert c6["unique_chunks"] == 4030

    assert sha256_file(
        previous_c6 / "website_chunks.json"
    ) == c6["corpus_sha256"]

    assert c6["source_documents_sha256"] == (
        EXPECTED_CORPUS_HASH
    )

    original_c6_chunks = load_json(
        previous_c6 / "website_chunks.json"
    )

    source_lookup = {
        d["source"]: d["content"]
        for d in documents
    }

    assert len(original_c6_chunks) == 4030

    assert all(
        c["content"] in source_lookup[c["source"]]
        for c in original_c6_chunks
    )

    new_c6 = OUTPUT / "E0-C6"
    new_c6.mkdir(exist_ok=True)

    for filename in [
        "website_chunks.json",
        "corpus_statistics.json"
    ]:

        shutil.copy2(
            previous_c6 / filename,
            new_c6 / filename
        )

        assert sha256_file(
            previous_c6 / filename
        ) == sha256_file(
            new_c6 / filename
        )

    print("C6 preserved: PASSED")

    # ----------------------------------------------
    # C7: SEMANTIC PREPROCESSING
    # ----------------------------------------------

    semantic_started = time.perf_counter()

    segmented_documents = {
        d["document_id"]: create_segments(d["content"])
        for d in documents
    }

    all_segments = [
        segment
        for segmented in segmented_documents.values()
        for segment in segmented["segments"]
    ]

    print("\nTotal semantic segments:", len(all_segments))

    previous_cache = (
        PREVIOUS_OUTPUT / "semantic_embedding_cache.sqlite"
    )

    new_cache = (
        OUTPUT / "semantic_embedding_cache.sqlite"
    )

    assert previous_cache.exists()

    if not new_cache.exists():

        # SQLite backup creates a consistent database copy.
        with sqlite3.connect(previous_cache) as old_db:
            with sqlite3.connect(new_cache) as new_db:
                old_db.backup(new_db)

    connection = initialise_cache()

    assert connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok"

    required_keys = {
        embedding_key(s)
        for s in all_segments
    }

    cached_keys = {
        row[0]
        for row in connection.execute(
            "SELECT cache_key FROM embeddings"
        )
    }

    assert required_keys <= cached_keys, (
        "Unexpected semantic segment cache mismatch"
    )

    print("Semantic embedding cache reuse: PASSED")
    print("Reusable embeddings:", len(required_keys))

    try:

        embedding_started = time.perf_counter()

        populate_embedding_cache(
            connection,
            all_segments
        )

        embedding_seconds = (
            time.perf_counter() - embedding_started
        )

        c7 = generate_corpus(
            config_id="E0-C7",
            documents=documents,
            chunk_function=lambda d: semantic_chunks(
                segmented_documents[d["document_id"]],
                connection
            ),
            method="embedding_based_semantic",
            size=SEMANTIC_TARGET,
            overlap=SEMANTIC_OVERLAP,
            maximum=SEMANTIC_MAX
        )

    finally:

        connection.close()

    unique_segments = set(all_segments)

    preprocessing = {
        "total_segments": len(all_segments),
        "unique_segments": len(unique_segments),
        "unique_segment_tokens": sum(
            count_tokens(s) for s in unique_segments
        ),
        "embedding_seconds_current_session": round(
            embedding_seconds, 3
        ),
        "semantic_preprocessing_seconds_current_session": round(
            time.perf_counter() - semantic_started, 3
        )
    }

    save_json(
        OUTPUT / "semantic_preprocessing_statistics.json",
        preprocessing
    )

    # ----------------------------------------------
    # COMPLETION
    # ----------------------------------------------

    completion = {
        "experiment": "E0_chunking_strategy_comparison",
        "completed_at": utc_now(),
        "expected_configurations": 2,
        "completed_configurations": 2,
        "all_validations_passed": True,
        "total_unique_chunks": (
            c6["unique_chunks"] + c7["unique_chunks"]
        ),
        "total_estimated_embedding_tokens": (
            c6["estimated_embedding_tokens"]
            + c7["estimated_embedding_tokens"]
        ),
        "experiment_manifest_sha256": sha256_file(
            manifest_path
        ),
        "frozen_questions_sha256": sha256_file(
            OUTPUT / "evaluation_questions.json"
        ),
        "configurations": [c6, c7],
        "revision": 2,
        "c6_reused": True,
        "c7_source_integrity_validated": True
    }

    save_json(completion_path, completion)

    print("\n=== CHUNKING STRATEGY GENERATION COMPLETE ===")

    for stats in [baseline, c6, c7]:

        print(
            stats["configuration"],
            "| Chunks:", stats["unique_chunks"],
            "| Mean tokens:", stats["token_statistics"]["mean"],
            "| Median:", stats["token_statistics"]["median"],
            "| Maximum:", stats["token_statistics"]["maximum"]
        )

    print("\nSemantic preprocessing:")
    print(json.dumps(preprocessing, indent=2))

    print("\nAll validations passed: True")


if __name__ == "__main__":
    main()
