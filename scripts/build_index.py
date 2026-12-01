from src.chunking.chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.scraping.webpage_processor import WebpageProcessor
from src.vectorstore.chroma_vector_store import ChromaVectorStore
from src.scraping.PDF_processor import PDFProcessor
import asyncio
from urllib.parse import urlparse
import json

MAX_CHARS = 12000

def main():

    seed_urls = [
        "https://bepartofresearch.nihr.ac.uk/",
        "https://sites.google.com/nihr.ac.uk/pof-support-pages/",
        "https://www.nihr.ac.uk/funding-opportunities",
        "https://www.gov.uk/government/organisations/medicines-and-healthcare-products-regulatory-agency",
#        "https://www.hra.nhs.uk/planning-and-improving-research/policies-standards-legislation/",
        "https://www.hra.nhs.uk/approvals-amendments/",
        "https://www.hra.nhs.uk/planning-and-improving-research/"
    ]

    print("=== Initialising components ===")
    print("BUILD_INDEX IS RUNNING")

    cleaner = HTMLCleaner()

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100,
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
    
        crawler = Crawler(
            seed_url=base_url,
            max_pages=100,
            delay_seconds=0,
        )

        processor = WebpageProcessor(
            crawler=crawler,
            cleaner=cleaner,
            chunker=chunker,
        )

        chunks = processor.process_web(
            chunking_strategy="fixed"
        )

        print(f"Generated {len(chunks)} chunks from {base_url}")


        filtered_chunks = []

        for chunk in chunks:
            if len(chunk.content) > MAX_CHARS:
                print(
                    f"Skipping oversized chunk from {chunk.source}: "
                    f"{len(chunk.content)} chars"
                )
                continue

            filtered_chunks.append(chunk)

        all_chunks.extend(filtered_chunks)

    print(f"\nTotal chunks from all websites: {len(all_chunks)}")


    processor = PDFProcessor(chunk_size=500, chunk_overlap=50)

    # Process your PDF - Update the path to your PDF file
    pdf_path = "Chapter15.pdf"

    try:
        # Process PDF with semantic chunking
        chunks = processor.process_pdf(
            pdf_path=pdf_path,
            chunking_strategy='semantic'  # or 'fixed' or 'tokens'
        )

        print(f"Successfully processed PDF and created {len(chunks)} chunks")

    except FileNotFoundError:
        print(f"PDF file not found: {pdf_path}")
        print("Please update the pdf_path variable with a valid PDF file")
        chunks = []
    except Exception as e:
        print(f"Error processing PDF: {e}")
        chunks = []

    texts = [
        chunk.content
        for chunk in all_chunks
    ]
    print("Number of texts:", len(texts))
    print("First text length:", len(texts[0]))
    print("Longest text length:", max(len(t) for t in texts))
    print("Empty texts:", sum(1 for t in texts if not t.strip()))

    embeddings = embedding_generator.generate_embeddings_batch(
        texts,
        batch_size=20,
    )

    print(f"Generated {len(embeddings)} embeddings")

    if not embeddings:
        print("No embeddings generated. Stopping index build.")
        return

    if len(embeddings) != len(all_chunks):
        print(
            f"Mismatch: {len(all_chunks)} chunks but "
            f"{len(embeddings)} embeddings. Stopping."
        )
        return

    failed_embeddings = sum(
        embedding is None
        for embedding in embeddings
    )

    if failed_embeddings > 0:
        raise RuntimeError(
            f"Indexing stopped: {failed_embeddings} "
            "embeddings failed to generate."
        )

    vector_store.add_chunks(
        chunks=all_chunks,
        embeddings=embeddings,
    )

    count = vector_store.collection.count()

    print("\n=== Index summary ===")

    print(
        f"Collection 'nihr_rag' contains {count} chunks"
    )

    with open("./data/website_chunks.json", "w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "content": c.content,
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "metadata": c.metadata,
                }
                for c in all_chunks #website_chunks
            ],
            f,
            ensure_ascii=False,
            indent=2,
        )

if __name__ == "__main__":
    main()