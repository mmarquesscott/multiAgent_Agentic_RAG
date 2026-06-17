from src.chunking.chunker import TextChunker


def main():
    sample_text = """
    Health and care research improves lives.

    Clinical trials help determine whether new treatments are safe and effective.

    Participants play an important role in advancing medical knowledge.

    The National Institute for Health and Care Research supports research across the UK.

    Be Part of Research helps people find studies they can take part in.
    """

    # Create the chunker
    chunker = TextChunker(
        chunk_size=30,
        chunk_overlap=5,
    )

    # Test fixed-size chunking
    print("\n=== FIXED SIZE CHUNKING ===")
    fixed_chunks = chunker.chunk_by_fixed_size(
        text=sample_text,
        source="test_source",
    )

    print(f"Number of chunks: {len(fixed_chunks)}")

    for chunk in fixed_chunks:
        print("\n" + "-" * 50)
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Tokens: {chunk.metadata['token_count']}")
        print("\nContent:")
        print(chunk.content)

    # Test token-based chunking
    print("\n=== TOKEN CHUNKING ===")

    token_chunks = chunker.chunk_by_tokens(
        text=sample_text,
        source="test_source",
    )

    print(f"Number of chunks: {len(token_chunks)}")

    for chunk in token_chunks:
        print("\n" + "-" * 50)
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Tokens: {chunk.metadata['token_count']}")
        print("\nContent:")
        print(chunk.content)

    # Test semantic chunking
    print("\n=== SEMANTIC CHUNKING ===")

    semantic_chunks = chunker.chunk_by_semantic(
        text=sample_text,
        source="test_source",
    )

    print(f"Number of chunks: {len(semantic_chunks)}")

    for chunk in semantic_chunks:
        print("\n" + "-" * 50)
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Tokens: {chunk.metadata['token_count']}")
        print("\nContent:")
        print(chunk.content)


if __name__ == "__main__":
    main()