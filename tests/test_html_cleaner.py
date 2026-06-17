from bs4 import BeautifulSoup
from src.scraping.html_cleaner import HTMLCleaner

html = """
<html>
<head><title>Test Page</title></head>
<body>
    <header>Navigation menu</header>

    <main role="main">
        <h1>Health Research</h1>
        <p>This is important research content.</p>
        <p>NIHR supports health and care research.</p>
    </main>

    <footer>Footer links</footer>
    <script>alert("noise")</script>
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
print("Extracted text:")
print(text)