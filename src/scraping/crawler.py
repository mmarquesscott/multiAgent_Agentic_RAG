import time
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

        for a in soup.select("a[href]"):
            href = a.get("href", "").strip()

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
    
    
    def crawl(self):
        seen = set()
        queued = {self.seed_canon}
        queue = deque([self.seed_canon])

        while queue and len(seen) < self.max_pages:
            url = queue.popleft()
            url = self.canonicalize_url(url)

            if url in seen:
                continue

            seen.add(url)

            try:
                response = self.fetch_html(url)

                content_type = response.headers.get("Content-Type", "")

                if response.status_code != 200:
                    continue

                if "text/html" not in content_type:
                    continue

                final_url = self.canonicalize_url(response.url)
                html = response.text

                yield {
                    "url": url,
                    "final_url": final_url,
                    "status_code": response.status_code,
                    "content_type": content_type,
                    "html": html,
                }

                for next_url in self.extract_links(html, final_url):
                    if next_url not in seen and next_url not in queued:
                        queue.append(next_url)
                        queued.add(next_url)

            except requests.RequestException as error:
                print(f"Skipping {url}: {error}")

            finally:
                if self.delay_seconds:
                    time.sleep(self.delay_seconds)