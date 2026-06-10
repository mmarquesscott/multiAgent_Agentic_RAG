from bs4 import BeautifulSoup

from src.scraping.html_cleaner import HTMLCleaner


html = """
<html>
    <head><title>Test Page</title></head>
    <body>
        <header>Navigation menu</header>
        <main>
            <h1>Hello RAG</h1>
            <p>This is the main content for testing.</p>
        </main>
        <footer>Footer text</footer>
    </body>
</html>
"""

soup = BeautifulSoup(html, "lxml")

cleaner = HTMLCleaner()

text, title, main_container = cleaner.extract_clean_main_text(
    soup=soup,
    page_url="https://example.com"
)

print("Title:", title)
print("Text:", text)