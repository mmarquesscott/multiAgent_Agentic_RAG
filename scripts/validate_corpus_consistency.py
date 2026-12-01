
import json
import hashlib
import re
import chromadb

from pathlib import Path
from collections import Counter


# Configuration
JSON_PATH = Path("data/website_chunks.json")
CHROMA_PATH = "./data/chroma_db"
COLLECTION_NAME = "nihr_rag"

EXPECTED_CHUNKS = 5321
MAX_CHUNK_SIZE = 500


def calculate_hash(text):
    """
    Reproduce the canonicalisation and SHA-256 hashing
    implemented in WebpageProcessor.
    """

    canonical = (text or "").strip().lower()
    canonical = re.sub(r"\s+", " ", canonical)

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def main():

    print("Starting corpus consistency validation...")

    # --------------------------------------------------
    # 1. Load the JSON corpus
    # --------------------------------------------------

    if not JSON_PATH.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {JSON_PATH}"
        )

    with JSON_PATH.open("r", encoding="utf-8") as f:
        records = json.load(f)

    json_chunks = {}

    duplicate_records = 0
    conflicting_ids = []
    invalid_hashes = []
    invalid_ids = []

    # --------------------------------------------------
    # 2. Validate JSON records
    # --------------------------------------------------

    for record in records:

        chunk_id = record["chunk_id"]
        content = record["content"]
        source = record["source"]
        metadata = record.get("metadata") or {}

        content_hash = calculate_hash(content)

        expected_id = (
            f"{source}_h_{content_hash[:16]}"
        )

        # Validate chunk identifier
        if chunk_id != expected_id:
            invalid_ids.append(chunk_id)

        # Validate stored content hashes
        if (
            metadata.get("content_hash") != content_hash
            or metadata.get("content_hash_short")
            != content_hash[:16]
        ):
            invalid_hashes.append(chunk_id)

        # Identify duplicate chunk IDs
        if chunk_id in json_chunks:

            duplicate_records += 1

            if json_chunks[chunk_id] != content:
                conflicting_ids.append(chunk_id)

            continue

        json_chunks[chunk_id] = content

    # --------------------------------------------------
    # 3. Load existing Chroma collection
    # --------------------------------------------------

    print("Loading Chroma collection...")

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    results = collection.get(
        include=["documents"]
    )

    chroma_chunks = dict(
        zip(
            results["ids"],
            results["documents"]
        )
    )

    # --------------------------------------------------
    # 4. Compare chunk identifiers
    # --------------------------------------------------

    json_ids = set(json_chunks)
    chroma_ids = set(chroma_chunks)

    missing_from_chroma = json_ids - chroma_ids
    missing_from_json = chroma_ids - json_ids

    common_ids = json_ids & chroma_ids

    # --------------------------------------------------
    # 5. Compare textual content
    # --------------------------------------------------

    content_mismatches = [
        chunk_id
        for chunk_id in common_ids
        if json_chunks[chunk_id]
        != chroma_chunks[chunk_id]
    ]

    # --------------------------------------------------
    # 6. Measure remaining content duplication
    # --------------------------------------------------

    hash_counts = Counter(
        calculate_hash(content)
        for content in json_chunks.values()
    )

    unique_content_hashes = len(hash_counts)

    remaining_duplicates = (
        len(json_chunks) - unique_content_hashes
    )

    duplication_rate = (
        remaining_duplicates / len(json_chunks) * 100
        if json_chunks else 0
    )

    duplicate_content_groups = sum(
        count > 1
        for count in hash_counts.values()
    )

    # --------------------------------------------------
    # 7. Validate chunk lengths
    # --------------------------------------------------

    character_lengths = [
        len(content)
        for content in json_chunks.values()
    ]

    oversized_chunks = sum(
        length > MAX_CHUNK_SIZE
        for length in character_lengths
    )

    empty_chunks = sum(
        not content.strip()
        for content in json_chunks.values()
    )

    # --------------------------------------------------
    # 8. Print validation results
    # --------------------------------------------------

    print("\n=== CORPUS CONSISTENCY VALIDATION ===")

    print("Collection:", COLLECTION_NAME)
    print("Original JSON records:", len(records))
    print("Duplicate JSON records:", duplicate_records)
    print("Unique JSON identifiers:", len(json_ids))
    print("Unique Chroma identifiers:", len(chroma_ids))
    print("Matching identifiers:", len(common_ids))

    print("\n=== CONSISTENCY CHECKS ===")

    print(
        "Missing from Chroma:",
        len(missing_from_chroma)
    )

    print(
        "Missing from JSON:",
        len(missing_from_json)
    )

    print(
        "Content mismatches:",
        len(content_mismatches)
    )

    print(
        "Conflicting duplicate IDs:",
        len(conflicting_ids)
    )

    print(
        "Invalid content hashes:",
        len(invalid_hashes)
    )

    print(
        "Invalid chunk identifiers:",
        len(invalid_ids)
    )

    print("\n=== CONTENT DUPLICATION ===")

    print(
        "Unique canonical content hashes:",
        unique_content_hashes
    )

    print(
        "Remaining duplicate content:",
        remaining_duplicates
    )

    print(
        "Duplicate content groups:",
        duplicate_content_groups
    )

    print(
        f"Remaining duplication rate: "
        f"{duplication_rate:.2f}%"
    )

    print("\n=== CHUNK LENGTH VALIDATION ===")

    if character_lengths:

        print(
            "Minimum characters:",
            min(character_lengths)
        )

        print(
            "Maximum characters:",
            max(character_lengths)
        )

        print(
            "Mean characters:",
            round(
                sum(character_lengths)
                / len(character_lengths),
                2
            )
        )

    print(
        "Chunks exceeding 500 characters:",
        oversized_chunks
    )

    print("Empty chunks:", empty_chunks)

    # --------------------------------------------------
    # 9. Determine validation status
    # --------------------------------------------------

    checks = [
        missing_from_chroma,
        missing_from_json,
        content_mismatches,
        conflicting_ids,
        invalid_hashes,
        invalid_ids
    ]

    corpus_valid = (
        not any(checks)
        and len(common_ids) == EXPECTED_CHUNKS
        and collection.count() == EXPECTED_CHUNKS
    )

    chunk_lengths_valid = (
        bool(character_lengths)
        and oversized_chunks == 0
        and empty_chunks == 0
    )

    print("\n=== FINAL RESULT ===")

    if corpus_valid:
        print("CORPUS CONSISTENCY VALIDATION PASSED")
    else:
        print("CORPUS CONSISTENCY VALIDATION FAILED")

    if chunk_lengths_valid:
        print("CHUNK LENGTH VALIDATION PASSED")
    else:
        print("CHUNK LENGTH VALIDATION FAILED")

    if remaining_duplicates > 0:
        print(
            "NOTE: Some canonical content is repeated "
            "under different chunk identifiers."
        )

    if corpus_valid and chunk_lengths_valid:
        print("\nOVERALL VALIDATION PASSED")
    else:
        print("\nOVERALL VALIDATION FAILED")


if __name__ == "__main__":
    main()
