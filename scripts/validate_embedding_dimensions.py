
import chromadb
import numpy as np
from collections import Counter

EXPECTED_DIMENSIONS = 1536

client = chromadb.PersistentClient(
    path="./data/chroma_db"
)

collection = client.get_collection(
    name="nihr_rag"
)

results = collection.get(
    include=["embeddings"]
)

embeddings = results["embeddings"]
ids = results["ids"]

dimension_counts = Counter()
invalid_embeddings = []

for chunk_id, embedding in zip(ids, embeddings):

    if embedding is None:
        invalid_embeddings.append(
            (chunk_id, "Missing embedding")
        )
        continue

    dimensions = len(embedding)
    dimension_counts[dimensions] += 1

    if dimensions != EXPECTED_DIMENSIONS:
        invalid_embeddings.append(
            (chunk_id, f"Invalid dimensions: {dimensions}")
        )

    elif not np.all(np.isfinite(embedding)):
        invalid_embeddings.append(
            (chunk_id, "Non-finite values")
        )

    elif np.linalg.norm(embedding) == 0:
        invalid_embeddings.append(
            (chunk_id, "Zero vector")
        )

print("\n=== EMBEDDING DIMENSION VALIDATION ===")

print("Collection:", collection.name)
print("Total indexed chunks:", collection.count())
print("Total retrieved embeddings:", len(embeddings))
print("Expected dimensions:", EXPECTED_DIMENSIONS)

print("\nDimension distribution:")

for dimension, count in dimension_counts.items():
    print(f"{dimension} dimensions: {count} embeddings")

print("\nInvalid embeddings:", len(invalid_embeddings))

if (
    not invalid_embeddings
    and len(embeddings) == collection.count()
    and collection.count() > 0
):
    print("VALIDATION PASSED")
else:
    print("VALIDATION FAILED")

    for item in invalid_embeddings:
        print(item)
