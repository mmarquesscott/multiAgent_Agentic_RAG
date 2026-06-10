from src.scraping.crawler import Crawler
from src.scraping.html_cleaner import HTMLCleaner
from src.scraping.webpage_processor import WebpageProcessor


crawler = Crawler(
    seed_url="https://example.com",
    max_pages=1,
    delay_seconds=0,
)

cleaner = HTMLCleaner()

processor = WebpageProcessor(
    crawler=crawler,
    cleaner=cleaner,
    chunker=None,
)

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