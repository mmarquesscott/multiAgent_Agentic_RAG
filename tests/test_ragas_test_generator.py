from src.domain.document_chunk import DocumentChunk
from src.evaluation.ragas_test_generator import RAGASTestGenerator


def main():
    chunks = [
        DocumentChunk(
            content=(
                "Clinical trials are research studies that test whether "
                "new treatments are safe and effective."
            ),
            chunk_id="test_chunk_1",
            source="test_source",
            metadata={"topic": "clinical trials"},
        ),
        DocumentChunk(
            content=(
                "People can take part in health and care research by "
                "searching for studies on Be Part of Research."
            ),
            chunk_id="test_chunk_2",
            source="test_source",
            metadata={"topic": "participation"},
        ),
    ]

    generator = RAGASTestGenerator()

    dataset = generator.generate_test_dataset(
        chunks=chunks,
        num_questions=3,
    )

    print(dataset)


if __name__ == "__main__":
    main()