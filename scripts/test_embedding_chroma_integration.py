from src.domain.document_chunk import DocumentChunk
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():
    chunks = [
        DocumentChunk(
            content="Health research improves patient care.",
            chunk_id="chunk_1",
            source="test_source",
            metadata={"topic": "health research"},
        ),
        DocumentChunk(
            content="Clinical trials test whether treatments are safe and effective.",
            chunk_id="chunk_2",
            source="test_source",
            metadata={"topic": "clinical trials"},
        ),
    ]

    embedding_generator = EmbeddingGenerator()

    texts = [chunk.content for chunk in chunks]
    embeddings = embedding_generator.generate_embeddings_batch(texts)

    print("Embeddings generated:", len(embeddings))
    print("Embedding dimension:", len(embeddings[0]))

    vector_store = ChromaVectorStore(
        collection_name="test_embedding_chroma",
        persist_directory="./data/chroma_db",
    )

    vector_store.reset_collection()

    vector_store.add_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )

    vector_store.get_collection_info()

    query = "What are clinical trials?"

    query_embedding = embedding_generator.generate_embedding(query)

    results = vector_store.similarity_search(
        query_embedding=query_embedding,
        n_results=2,
    )

    print("\nSearch results:")
    print(results)


if __name__ == "__main__":
    main()