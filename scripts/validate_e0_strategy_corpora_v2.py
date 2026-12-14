import json
import statistics
import re

from pathlib import Path

import tiktoken


SOURCE = Path("data/experiments/E0_chunking")

STRATEGIES = Path(
    "data/experiments/E0_chunking_strategies_v2"
)

CONFIGURATIONS = {
    "E0-C2": SOURCE / "configurations/E0-C2",
    "E0-C6": STRATEGIES / "E0-C6",
    "E0-C7": STRATEGIES / "E0-C7"
}

encoding = tiktoken.get_encoding("cl100k_base")


def load(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def canonicalise(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def measure_overlap(previous, current):

    # Measure exact shared text at the end of the
    # previous chunk and beginning of the next chunk.

    maximum = min(len(previous), len(current))

    for size in range(maximum, 0, -1):

        if previous[-size:] == current[:size]:

            return len(
                encoding.encode_ordinary(
                    current[:size]
                )
            )

    return 0


documents = load(
    SOURCE / "source_documents.json"
)

expected_sources = {
    document["source"]: document["content"]
    for document in documents
}

results = []

for config_id, directory in CONFIGURATIONS.items():

    chunks = load(
        directory / "website_chunks.json"
    )

    grouped = {}

    for chunk in chunks:

        grouped.setdefault(
            chunk["source"], []
        ).append(chunk)

    missing = set(expected_sources) - set(grouped)

    canonical_chunks = {
        canonicalise(chunk["content"])
        for chunk in chunks
    }

    overlaps = []
    overlap_percentages = []

    skipped_pairs = 0

    for source, records in grouped.items():

        records.sort(
            key=lambda item: item["chunk_index"]
        )

        for previous, current in zip(
            records, records[1:]
        ):

            if (
                current["chunk_index"]
                != previous["chunk_index"] + 1
            ):
                skipped_pairs += 1
                continue

            overlap = measure_overlap(
                previous["content"],
                current["content"]
            )

            overlaps.append(overlap)

            overlap_percentages.append(
                100 * overlap /
                previous["metadata"]["token_count"]
            )

    result = {
        "configuration": config_id,
        "unique_chunks": len(chunks),
        "retained_sources": len(grouped),
        "missing_sources": [
            {
                "source": source,
                "document_tokens": len(
                    encoding.encode_ordinary(
                        expected_sources[source]
                    )
                ),
                "full_document_retained_elsewhere": (
                    canonicalise(
                        expected_sources[source]
                    ) in canonical_chunks
                )
            }
            for source in sorted(missing)
        ],
        "adjacent_pairs_measured": len(overlaps),
        "pairs_skipped_due_to_deduplication": (
            skipped_pairs
        ),
        "mean_overlap_tokens": round(
            statistics.mean(overlaps), 2
        ),
        "median_overlap_tokens": (
            statistics.median(overlaps)
        ),
        "maximum_overlap_tokens": max(overlaps),
        "mean_overlap_percentage": round(
            statistics.mean(overlap_percentages), 2
        ),
        "zero_overlap_pairs": sum(
            overlap == 0 for overlap in overlaps
        ),
        "zero_overlap_percentage": round(
            100 * sum(
                overlap == 0 for overlap in overlaps
            ) / len(overlaps), 2
        )
    }

    results.append(result)

    print("\n" + "=" * 60)
    print(json.dumps(result, indent=2))


output = STRATEGIES / "corpus_comparison_validation.json"

output.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nResults saved to:", output)
