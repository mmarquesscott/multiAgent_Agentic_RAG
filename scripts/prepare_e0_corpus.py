import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone

from src.chunking.chunker import TextChunker


INPUT = Path("data/website_chunks.json")
OUTPUT = Path("data/experiments/E0_chunking")

OUTPUT.mkdir(parents=True, exist_ok=True)

documents_path = OUTPUT / "source_documents.json"
manifest_path = OUTPUT / "corpus_manifest.json"
excluded_path = OUTPUT / "excluded_sources.json"

# Prevent accidental overwriting of a frozen corpus
for path in [documents_path, manifest_path, excluded_path]:
    if path.exists():
        raise FileExistsError(
            f"Frozen corpus file already exists: {path}"
        )


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


with INPUT.open(encoding="utf-8") as f:
    records = json.load(f)


pages = defaultdict(dict)

for chunk in records:
    source = chunk["source"]
    start = chunk["metadata"]["char_start"]

    existing = pages[source].get(start)

    if existing is not None:
        if (
            existing["content"] != chunk["content"]
            or existing["metadata"]["char_end"]
            != chunk["metadata"]["char_end"]
        ):
            raise ValueError(
                f"Conflicting chunk positions: {source}"
            )

    pages[source].setdefault(start, chunk)


chunker = TextChunker(
    chunk_size=500,
    chunk_overlap=100
)

documents = []
excluded = []
results = Counter()


for source, positions in pages.items():

    ordered = sorted(
        positions.values(),
        key=lambda c: c["metadata"]["char_start"]
    )

    covered_end = 0
    has_gap = False

    for chunk in ordered:

        start = chunk["metadata"]["char_start"]
        end = chunk["metadata"]["char_end"]

        if start > covered_end:
            has_gap = True
            break

        covered_end = max(covered_end, end)

    if has_gap:
        results["excluded_gaps"] += 1

        excluded.append({
            "source": source,
            "reason": "positional_gap"
        })

        continue

    text = ordered[0]["content"]
    failed = False

    for previous, current in zip(
        ordered, ordered[1:]
    ):

        left = previous["content"]
        right = current["content"]

        expected = (
            previous["metadata"]["char_end"]
            - current["metadata"]["char_start"]
        )

        if expected == 0:
            text += right
            continue

        maximum = min(
            expected + 5,
            len(left),
            len(right)
        )

        actual = next(
            (
                size
                for size in range(maximum, 0, -1)
                if left[-size:] == right[:size]
            ),
            0
        )

        if actual == 0:
            failed = True
            break

        text += right[actual:]

    if failed:
        results["reconstruction_failed"] += 1

        excluded.append({
            "source": source,
            "reason": "reconstruction_failed"
        })

        continue

    regenerated = chunker.chunk_by_fixed_size(
        text,
        source
    )

    original_keys = {
        (
            c["metadata"]["char_start"],
            c["metadata"]["char_end"],
            c["content"]
        )
        for c in ordered
    }

    regenerated_keys = {
        (
            c.metadata["char_start"],
            c.metadata["char_end"],
            c.content
        )
        for c in regenerated
    }

    missing = original_keys - regenerated_keys
    additional = regenerated_keys - original_keys

    if missing:
        results["position_mismatch_sources"] += 1

        excluded.append({
            "source": source,
            "reason": "position_mismatch",
            "missing_records": len(missing)
        })

        continue

    unexplained = []

    for start, end, content in additional:

        is_redundant_tail = (
            len(content) <= 100
            and text.endswith(content)
            and any(
                c["content"].endswith(content)
                and c["metadata"]["char_start"] <= start
                for c in ordered
            )
        )

        if not is_redundant_tail:
            unexplained.append(content)

    if unexplained:
        results["unresolved_sources"] += 1

        excluded.append({
            "source": source,
            "reason": "unexplained_additional_chunks",
            "count": len(unexplained)
        })

        continue

    documents.append({
        "document_id": sha256_text(source),
        "source": source,
        "content": text,
        "character_count": len(text),
        "token_count": chunker.count_tokens(text),
        "content_hash": sha256_text(text),
        "original_chunk_ids": [
            c["chunk_id"] for c in ordered
        ],
        "original_chunk_count": len(original_keys),
        "redundant_trailing_chunks": len(additional),
        "validation_status": "accepted"
    })

    results["accepted_sources"] += 1
    results["redundant_trailing_chunks"] += len(
        additional
    )


# Verify consistency with the completed diagnostic
assert len(pages) == 364
assert len(documents) == 330
assert len(excluded) == 34

assert sum(
    d["character_count"] for d in documents
) == 1614479

assert sum(
    d["original_chunk_count"] for d in documents
) == 4427

assert results["redundant_trailing_chunks"] == 8


with documents_path.open("w", encoding="utf-8") as f:
    json.dump(
        documents,
        f,
        indent=2,
        ensure_ascii=False
    )


with excluded_path.open("w", encoding="utf-8") as f:
    json.dump(
        excluded,
        f,
        indent=2,
        ensure_ascii=False
    )


manifest = {
    "experiment": "E0_chunking_sensitivity",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "corpus_type": "reconstructed_historical_subset",
    "original_corpus": str(INPUT),
    "original_corpus_sha256": sha256_file(INPUT),
    "original_json_records": len(records),
    "original_unique_chunks": len({
        c["chunk_id"] for c in records
    }),
    "original_sources": len(pages),
    "accepted_sources": len(documents),
    "excluded_sources": len(excluded),
    "source_coverage": len(documents) / len(pages),
    "retained_original_chunks": sum(
        d["original_chunk_count"] for d in documents
    ),
    "total_characters": sum(
        d["character_count"] for d in documents
    ),
    "total_document_tokens": sum(
        d["token_count"] for d in documents
    ),
    "baseline_chunk_size": 500,
    "baseline_chunk_overlap": 100,
    "chunking_unit": "characters",
    "reconstruction_overlap_tolerance": 5,
    "validation_results": dict(results),
    "source_documents_sha256": sha256_file(
        documents_path
    ),
    "excluded_sources_sha256": sha256_file(
        excluded_path
    ),
    "chunker_sha256": sha256_file(
        Path("src/chunking/chunker.py")
    ),
    "limitations": [
        "Original cleaned webpages were not persisted.",
        "Reconstruction is based on retained chunks.",
        "Complete recovery of original documents "
        "cannot be guaranteed.",
        "Sources with positional gaps or mismatches "
        "were excluded.",
        "Evaluation question coverage must be assessed "
        "before retrieval evaluation."
    ]
}


with manifest_path.open("w", encoding="utf-8") as f:
    json.dump(
        manifest,
        f,
        indent=2,
        ensure_ascii=False
    )


print("=== E0 CORPUS PREPARATION COMPLETE ===")
print("Accepted sources:", len(documents))
print("Excluded sources:", len(excluded))
print("Total characters:", manifest["total_characters"])
print("Retained chunks:", manifest["retained_original_chunks"])
print("Corpus SHA256:", manifest["source_documents_sha256"])
print("Output directory:", OUTPUT)