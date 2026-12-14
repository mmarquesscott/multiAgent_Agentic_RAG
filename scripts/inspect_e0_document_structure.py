import json
import re
import statistics
import tiktoken

from pathlib import Path

ROOT = Path("data/experiments/E0_chunking")

with (ROOT / "source_documents.json").open(
    encoding="utf-8"
) as f:
    documents = json.load(f)

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(encoding.encode(text))


paragraph_counts = []
sentence_counts = []
paragraph_tokens = []
sentence_tokens = []

documents_with_newlines = 0
documents_with_paragraphs = 0
documents_without_sentences = 0

for document in documents:

    text = document["content"]

    if "\n" in text:
        documents_with_newlines += 1

    if re.search(r"\n\s*\n", text):
        documents_with_paragraphs += 1

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip()
    ]

    if len(sentences) <= 1:
        documents_without_sentences += 1

    paragraph_counts.append(len(paragraphs))
    sentence_counts.append(len(sentences))

    paragraph_tokens.extend(
        count_tokens(p) for p in paragraphs
    )

    sentence_tokens.extend(
        count_tokens(s) for s in sentences
    )


def describe(name, values):

    print(f"\n{name}")
    print("-" * 50)
    print("Count:", len(values))
    print("Minimum:", min(values))
    print("Maximum:", max(values))
    print("Mean:", round(statistics.mean(values), 2))
    print("Median:", statistics.median(values))
    print(
        "Standard deviation:",
        round(statistics.pstdev(values), 2)
    )


print("=== SOURCE DOCUMENT STRUCTURE ===")

print("Total documents:", len(documents))

print(
    "Documents with newlines:",
    documents_with_newlines
)

print(
    "Documents with paragraph boundaries:",
    documents_with_paragraphs
)

print(
    "Documents without multiple detected sentences:",
    documents_without_sentences
)

describe("Paragraphs per document", paragraph_counts)
describe("Sentences per document", sentence_counts)
describe("Tokens per paragraph", paragraph_tokens)
describe("Tokens per sentence", sentence_tokens)

print("\n=== SIZE DISTRIBUTION ===")

for limit in [50, 90, 100, 150, 200, 500]:

    print(
        f"Paragraphs exceeding {limit} tokens:",
        sum(n > limit for n in paragraph_tokens)
    )

    print(
        f"Sentences exceeding {limit} tokens:",
        sum(n > limit for n in sentence_tokens)
    )

print("\n=== DOCUMENT SAMPLES ===")

for document in sorted(
    documents,
    key=lambda d: len(d["content"]),
    reverse=True
)[:3]:

    print("\nSource:", document["source"])
    print("First 1000 characters:")
    print(repr(document["content"][:1000]))

print("\nInspection completed.")