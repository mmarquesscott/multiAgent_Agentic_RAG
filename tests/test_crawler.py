from src.scraping.crawler import Crawler


BASE_URL = " https://sites.google.com/nihr.ac.uk/pof-support-pages/"

crawler = Crawler(
    seed_url=BASE_URL,
    max_pages=3,
    delay_seconds=0,
)

for page in crawler.crawl():
    print("URL:", page["final_url"])
    print("Status:", page["status_code"])
    print("HTML preview:", page["html"][:200])
    print("-" * 80)