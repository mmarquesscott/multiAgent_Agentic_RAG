from src.chunking.chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.scraping.webpage_processor import WebpageProcessor
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():
    base_url = "https://bepartofresearch.nihr.ac.uk/"

    print("=== Initialising components ===")

    crawler = Crawler(
        seed_url=base_url,
    )

    cleaner = HTMLCleaner()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    processor = WebpageProcessor(
        crawler=crawler,
        cleaner=cleaner,
        chunker=chunker,
    )

    embedding_generator = EmbeddingGenerator()

    vector_store = ChromaVectorStore(
        collection_name="nihr_rag",
        persist_directory="./data/chroma_db",
    )

    print("\n=== Resetting vector store ===")
    vector_store.reset_collection()

    print("\n=== Processing website ===")

    chunks = processor.process_web(
        chunking_strategy="semantic"
    )

    print(f"\nGenerated {len(chunks)} chunks")

    if not chunks:
        print("No chunks produced.")
        return

    print("\n=== Generating embeddings ===")

    texts = [chunk.content for chunk in chunks]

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
        chunks=chunks,
        embeddings=embeddings,
    )

    print("\n=== Index summary ===")

    vector_store.get_collection_info()

    print("\nIndex build complete.")


if __name__ == "__main__":
    main()