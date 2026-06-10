from src.scraping.constants import (
    NON_CONTENT_TAGS,
    PRESENTATION_ATTRS,
    CHROME_TAGS,
    CHROME_ROLES,
    NOISE_TEXT_PATTERNS,
    SVG_TAGS,
    BOILERPLATE_TAGS,
    BOILERPLATE_ROLES,
    BOILERPLATE_KEYWORDS,
    BOILERPLATE_TEXT_PATTERNS,
    _GOOGLESITES_NOISE_TEXT,
    _GOOGLESITES_ID_PREFIXES,
    _GOOGLESITES_ROLES,
    _RE_WS,
    _RE_STYLE_DISPLAY_NONE,
    _RE_STYLE_VIS_HIDDEN,
    _RE_STYLE_OPACITY_ZERO,
    _RE_STYLE_ZERO_SIZE,
    _RE_STYLE_CLIP,
)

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