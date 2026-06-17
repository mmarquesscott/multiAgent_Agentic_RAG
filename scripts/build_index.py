from src.chunking.chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.scraping.webpage_processor import WebpageProcessor
from src.vectorstore.chroma_vector_store import ChromaVectorStore


def main():
    seed_urls = [
#        "https://bepartofresearch.nihr.ac.uk/",
#        "https://www.nihr.ac.uk/",
        "https://sites.google.com/nihr.ac.uk/pof-support-pages/home"
#        "https://www.hra.nhs.uk/"
#        "https://www.gov.uk/government/organisations/medicines-and-healthcare-products-regulatory-agency/about",
    ]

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

    all_chunks = []

    for base_url in seed_urls:
        print(f"\n=== Processing website: {base_url} ===")

        crawler = Crawler(
            seed_url=base_url,
        )

        processor = WebpageProcessor(
            crawler=crawler,
            cleaner=cleaner,
            chunker=chunker,
        )

        chunks = processor.process_web(
            chunking_strategy="semantic"
        )

        print(f"Generated {len(chunks)} chunks from {base_url}")

        all_chunks.extend(chunks)

    print(f"\nTotal chunks from all websites: {len(all_chunks)}")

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