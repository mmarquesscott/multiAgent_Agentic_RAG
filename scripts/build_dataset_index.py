from src.chunking.chunker import TextChunker
from src.datasets.dataset_processor import DatasetProcessor
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():

    dataset_path = "./data/ISRCTN_studies.csv"

    print("=== Initialising components ===")

    processor = DatasetProcessor(dataset_path)

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    embedding_generator = EmbeddingGenerator()

    vector_store = ChromaVectorStore(
        collection_name="dataset_rag",
        persist_directory="./data/chroma_db",
    )

    print("\n=== Resetting vector store ===")

    vector_store.reset_collection()

    print("\n=== Processing dataset ===")

    pages = processor.process_dataset(max_rows=1000)

    all_chunks = []

    for page in pages:

        row_source = f"{page['source']}_row_{page['page_number']}"

        chunks = chunker.chunk_by_semantic(
            text=page["content"],
            source=row_source,
            page_num=page["page_number"],
        )

        all_chunks.extend(chunks)

    print(f"Generated {len(all_chunks)} chunks")

    if not all_chunks:
        print("No chunks generated.")
        return

    print("\n=== Generating embeddings ===")

    texts = [chunk.content for chunk in all_chunks]

    embeddings = (
        embedding_generator.generate_embeddings_batch(
            texts
        )
    )

    print(
        f"Generated {len(embeddings)} embeddings"
    )

    print("\n=== Storing in Chroma ===")

    vector_store.add_chunks(
        chunks=all_chunks,
        embeddings=embeddings,
    )

    print("\n=== Index summary ===")

    vector_store.get_collection_info()

    print("\nDataset indexing complete.")

if __name__ == "__main__":
    main()