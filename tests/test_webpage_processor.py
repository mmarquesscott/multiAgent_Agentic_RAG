from src.chunking.chunker import TextChunker
from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.scraping.webpage_processor import WebpageProcessor

from src.chunking.chunker import TextChunker

chunker = TextChunker(
    chunk_size=100,
    chunk_overlap=20,
)

crawler = Crawler(
    seed_url="https://sites.google.com/nihr.ac.uk/pof-support-pages/",
    max_pages=100,
    delay_seconds=0,
)

cleaner = HTMLCleaner()

processor = WebpageProcessor(
    crawler=crawler,
    cleaner=cleaner,
    chunker=chunker,
)

chunks = processor.process_web(chunking_strategy="semantic")

print("Chunks found:", len(chunks))

for chunk in chunks:
    print()
    print("ID:", chunk.chunk_id)
    print("Source:", chunk.source)
    print("Tokens:", chunk.metadata.get("token_count"))
    print("Content:")
    print(chunk.content[:300])

pages = processor.run_scraper()

print("Pages found:", len(pages))

for page in pages:
    print()
    print("Source:")
    print(page["source"])

    print()

    print("Title:")
    print(page.get("title"))

    print()

    print("Content preview:")
    print(page["content"][:300])

    print("-" * 80)