from dataclasses import dataclass, field
from typing import Dict, Any

from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever


@dataclass
class DocumentChunk:
    content: str
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)


def create_test_chunks():
    return [
        DocumentChunk(
            content="Ethics approval must be obtained before participant recruitment begins.",
            chunk_id="chunk_1",
            source="ethics_sop.pdf",
            page_number=5,
            chunk_index=0,
            metadata={"topic": "ethics"}
        ),
        DocumentChunk(
            content="The NIHR Research Delivery Network supports health and social care research.",
            chunk_id="chunk_2",
            source="nihr_rdn.pdf",
            page_number=2,
            chunk_index=1,
            metadata={"topic": "NIHR"}
        ),
        DocumentChunk(
            content="The Health Research Authority provides guidance on research approvals.",
            chunk_id="chunk_3",
            source="hra_guidance.pdf",
            page_number=3,
            chunk_index=2,
            metadata={"topic": "HRA"}
        ),
        DocumentChunk(
            content="Participant recruitment is supported through research delivery services.",
            chunk_id="chunk_4",
            source="recruitment.pdf",
            page_number=6,
            chunk_index=3,
            metadata={"topic": "recruitment"}
        ),
    ]


def main():
    chunks = create_test_chunks()

    retriever = BM25LangChainRetriever(
        chunks=chunks,
        top_k=3
    )

    query = "ethics approval recruitment"

    results = retriever.search(
        query,
        top_k=3,
        normalize_scores=True
    )

    print("\nQUERY:")
    print(query)

    print("\nRESULTS:")

    for rank, result in enumerate(results, start=1):
        print("-" * 60)
        print(f"Rank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Page: {result['metadata']['page_number']}")
        print(f"Raw BM25 score: {result['bm25_score']:.4f}")
        print(
            f"Normalized score: "
            f"{result.get('bm25_score_norm', 'N/A')}"
        )
        print(f"Text: {result['document']}")

    # Simple checks
    assert len(results) == 3
    assert results[0]["bm25_score"] >= results[1]["bm25_score"]
    assert 0.0 <= results[0]["bm25_score_norm"] <= 1.0

    empty_results = retriever.search("")
    assert empty_results == []

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()