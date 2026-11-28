import time
from src.scraping.html_cleaner import HTMLCleaner
from collections import deque
from urllib.parse import (
    parse_qsl,
    unquote,
    urlencode,
    urljoin,
    urlparse,
    urlsplit,
    urlunsplit,
)

from playwright.sync_api import sync_playwright

import requests
from bs4 import BeautifulSoup

from src.scraping.constants import (
    DELAY_SECONDS,
    DROP_QUERY_KEYS,
    MAX_PAGES,
    TIMEOUT,
    USER_AGENT,
)



class Crawler:

    def __init__(
        self,
        seed_url: str,
        max_pages: int = MAX_PAGES,
        timeout: int = TIMEOUT,
        delay_seconds: float = DELAY_SECONDS,
        user_agent: str = USER_AGENT,
        drop_query_keys: set[str] = DROP_QUERY_KEYS,
    ):

        self.seed_url = seed_url
        self.max_pages = max_pages
        self.timeout = timeout
        self.delay_seconds = delay_seconds
        self.user_agent = user_agent
        self.drop_query_keys = drop_query_keys
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

        self.seed_canon = self.canonicalize_url(seed_url)
        self.allowed_prefix = self.seed_canon

    def is_allowed(self, url: str) -> bool:
        """
        Check whether the URL belongs to the NIHR
        POF Support Pages website.
        """

        parsed = urlparse(url)

        if parsed.netloc != "sites.google.com":
            return False

        allowed_prefixes = (
            "/nihr.ac.uk/pof-support-pages",
            "/nihr.ac.uk/pof",
        )

        return parsed.path.startswith(
            allowed_prefixes
        )


    def fetch_html(self, url: str) -> requests.Response:
        response = self.session.get(
            url,
            timeout=self.timeout,
            allow_redirects=True,
        )
        response.raise_for_status()
        return response

    def same_site(self, a: str, b: str) -> bool:
        return urlparse(a).netloc == urlparse(b).netloc

    def canonicalize_url(
        self,
        url: str,
        drop_all_query: bool = True,
    ) -> str:
        url = url.strip()
        parts = urlsplit(url)

        # Lowercase scheme + host
        scheme = (parts.scheme or "https").lower()
        netloc = parts.netloc.lower()

        # Remove fragment
        fragment = ""

        # Normalize path
        path = unquote(parts.path or "/")

        if path.endswith("/index.html"):
            path = path[:-len("index.html")]
            
        # remove trailing slash except root
        if path != "/" and path.endswith("/"):
            path = path[:-1]

        # Normalize query
        if drop_all_query:
            query = ""
        else:
            q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if k not in DROP_QUERY_KEYS]
            query = urlencode(q, doseq=True)

        return urlunsplit((scheme, netloc, path, query, fragment))

    def extract_links(self, html: str, final_url: str) -> list[str]:
        soup = BeautifulSoup(html, "html.parser")
        links = []

        for a in soup.find_all("a", href=True):

            text = a.get_text(" ", strip=True)
            href = a["href"]

        for a in soup.select("a[href]"):
            href = a.get("href", "").strip()
#            print(a.get_text(" ", strip=True), "->", a["href"])

            if not href:
                continue

            if href.startswith(("#", "mailto:", "javascript:")):
                continue

            next_url = urljoin(final_url, href)
            next_url = self.canonicalize_url(next_url)

            if not self.same_site(self.seed_canon, next_url):
                continue

            if not next_url.startswith(self.allowed_prefix):
                continue

            links.append(next_url)

        return links

    def is_google_site(self, url: str) -> bool:
        parsed = urlparse(url)

        return parsed.netloc == "sites.google.com"
        
    def crawl(self):

        seen = set()

        queued = set()

        queue = deque([
            self.seed_canon
        ])

        queued.add(
            self.seed_canon
        )

        cleaner = HTMLCleaner()

        while queue and len(seen) < self.max_pages:

            url = queue.popleft()

            url = self.canonicalize_url(url)

            if url in seen:
                continue

            seen.add(url)

            try:

                # ==================================
                # 1. FETCH PAGE
                # ==================================

                if self.is_google_site(url):

                    result = self.fetch_google_site(
                        url
                    )

                    html = result["html"]

                    final_url = self.canonicalize_url(
                        result["final_url"]
                    )

                    status_code = result[
                        "status_code"
                    ]

                    content_type = result[
                        "content_type"
                    ]

                else:

                    response = self.fetch_html(
                        url
                    )

                    status_code = (
                        response.status_code
                    )

                    content_type = (
                        response.headers.get(
                            "Content-Type",
                            ""
                        )
                    )

                    if status_code != 200:
                        continue

                    if "text/html" not in content_type:
                        continue

                    final_url = (
                        self.canonicalize_url(
                            response.url
                        )
                    )

                    html = response.text

                # ==================================
                # 2. CHECK RESPONSE
                # ==================================

                if status_code != 200:
                    print(
                        f"Skipping {url}: "
                        f"status {status_code}"
                    )
                    continue

                # ==================================
                # 3. CLEAN PAGE
                # ==================================

                soup = BeautifulSoup(
                    html,
                    "html.parser"
                )

                (
                    raw_text,
                    page_title,
                    main_container
                ) = cleaner.extract_clean_main_text(
                    soup,
                    final_url
                )

                text = cleaner.normalize_text(
                    raw_text
                )

                # ==================================
                # 4. RETURN PAGE
                # ==================================

                if text:

                    yield {
                        "url": url,
                        "final_url": final_url,
                        "status_code": status_code,
                        "content_type": content_type,
                        "html": html,
                    }

                # ==================================
                # 5. DISCOVER NEW LINKS
                # ==================================

                next_links = self.extract_links(
                    html,
                    final_url
                )

                for next_url in next_links:

                    next_url = (
                        self.canonicalize_url(
                            next_url
                        )
                    )

                    if (
                        next_url not in seen
                        and next_url not in queued
                    ):

                        print(
                            "Adding to queue:",
                            next_url
                        )

                        queue.append(
                            next_url
                        )

                        queued.add(
                            next_url
                        )

            except requests.RequestException as error:

                print(
                    f"Skipping {url}: {error}"
                )

            except Exception as error:

                print(
                    f"Error crawling {url}: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )

            finally:

                if self.delay_seconds:

                    time.sleep(
                        self.delay_seconds
                    )

    def fetch_google_site(self, url: str):
        print(f"Playwright crawling: {url}")

        with sync_playwright() as p:

            browser = p.chromium.launch(
                headless=True
            )

            page = browser.new_page()

            try:
                response = page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=60000,
                )

                # Give Google Sites time to render page content
                page.wait_for_timeout(3000)

                html = page.content()

                final_url = page.url

                status_code = (
                    response.status
                    if response
                    else 200
                )

                print("Final URL:", final_url)
                print("HTML length:", len(html))

                return {
                    "html": html,
                    "final_url": final_url,
                    "status_code": status_code,
                    "content_type": "text/html",
                }

            finally:
                browser.close()