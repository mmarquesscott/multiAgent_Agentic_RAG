from src.domain.document_chunk import DocumentChunk
from src.vectorstore.chroma_vector_store import ChromaVectorStore


store = ChromaVectorStore(
    collection_name="test_chunks",
    persist_directory="./data/chroma_db",
)

store.reset_collection()

chunks = [
    DocumentChunk(
        content="Health research improves patient care.",
        chunk_id="chunk_1",
        source="test_source",
        metadata={"topic": "health"},
    ),
    DocumentChunk(
        content="Clinical trials test whether treatments are safe.",
        chunk_id="chunk_2",
        source="test_source",
        metadata={"topic": "trials"},
    ),
]

embeddings = [
    [0.1, 0.2, 0.3],
    [0.2, 0.1, 0.4],
]

store.add_chunks(chunks, embeddings)

store.get_collection_info()

results = store.similarity_search(
    query_embedding=[0.1, 0.2, 0.3],
    n_results=2,
)

print("Search results:")

for result in results:
    print(result)