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

import re
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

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
        seed_parsed = urlparse(self.seed_url)

        # Stay on the seed domain
        if parsed.netloc.lower() != seed_parsed.netloc.lower():
            return False

        # Only HTTP/HTTPS
        if parsed.scheme not in {"http", "https"}:
            return False

        # Special restriction for Google Sites
        if parsed.netloc.lower() == "sites.google.com":
            allowed_prefixes = (
                "/nihr.ac.uk/pof-support-pages",
                "/nihr.ac.uk/pof",
            )

            return parsed.path.startswith(
                allowed_prefixes
            )

        # Other same-domain websites are allowed
        return True


#    def fetch_html(self, url: str) -> requests.Response:
#        response = self.session.get(
#            url,
#            timeout=self.timeout,
#            allow_redirects=True,
#        )
#        response.raise_for_status()
#        return response

    def fetch_html(self, url: str):
        try:
            response = requests.get(
                url,
                headers={
                    "User-Agent": "AcademicResearchRAG/1.0"
                },
                timeout=30
            )

            response.raise_for_status()

            return response  # Return Response, not response.text

        except requests.exceptions.RequestException as e:
            print(f"Skipping {url}: {e}")
            return None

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

    def resolve_psp_link(
        self,
        link_text: str,
        href: str,
        current_url: str
    ):
        match = re.search(
            r"\bPSP\s*0*(\d+)\b",
            link_text,
            flags=re.IGNORECASE
        )

        if not match:
            return None

        number = int(match.group(1))
        psp_code = f"psp{number:03d}"

        # Already a public NIHR Google Sites URL
        if (
            "sites.google.com/nihr.ac.uk/" in href
            and "/d/" not in href
        ):
            return self.canonicalize_url(href)

        # Resolve Google Sites editor URL
        if (
            "sites.google.com/d/" in href
            and "/edit" in href
        ):
            parsed = urlparse(current_url)

            path = parsed.path.rstrip("/")

            # Remove an existing /pspNNN suffix
            path = re.sub(
                r"/psp\d{3}$",
                "",
                path,
                flags=re.IGNORECASE
            )

            return (
                f"{parsed.scheme}://"
                f"{parsed.netloc}"
                f"{path}/{psp_code}"
            )

        return None

    def extract_links(
        self,
        html: str,
        current_url: str
    ):

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        links = set()

        for anchor in soup.find_all(
            "a",
            href=True
        ):

            text = anchor.get_text(
                " ",
                strip=True
            )

            href = anchor["href"].strip()

            # ----------------------------------
            # Try PSP-specific resolution first
            # ----------------------------------

            resolved = self.resolve_psp_link(
                link_text=text,
                href=href,
                current_url=current_url
            )

            if resolved:

                print("\nRESOLVED PSP LINK")
                print("TEXT:", text)
                print("ORIGINAL:", href)
                print("RESOLVED:", resolved)

                absolute = resolved

            else:

                absolute = urljoin(
                    current_url,
                    href
                )

            absolute = self.canonicalize_url(
                absolute
            )

            if self.is_allowed(absolute):

                links.add(absolute)

        return links

    def is_google_site(self, url: str) -> bool:
        parsed = urlparse(url)

        return parsed.netloc == "sites.google.com"
    
    def crawl(self):
        seen = set()
#        queued = {self.seed_canon}
#        queue = deque([self.seed_canon])


        queued = set()  # prevents queue duplicates
        queue = deque([self.seed_canon])
        queued.add(self.seed_canon)

        cleaner = HTMLCleaner()

        while queue and len(seen) < self.max_pages:
            url = queue.popleft()

        #    print(f"\nCrawling: {url}")
            url = self.canonicalize_url(url)

            if url in seen:
                continue
            seen.add(url)

            try:
                response = self.fetch_html(url)

                if response is None:
                    continue

                content_type = response.headers.get("Content-Type", "").lower()

                if "text/html" in content_type:
                    html = response.text

                    # Continue with your existing HTML processing

                elif "application/pdf" in content_type:
                    pdf_content = response.content

                if response.status_code != 200:
                    continue

                if "text/html" not in content_type:
                    continue

                final_url = self.canonicalize_url(response.url)
                html = response.text

                soup = BeautifulSoup(html, "html.parser")

                raw_text, page_title, main_container = cleaner.extract_clean_main_text(soup, final_url)
                text = cleaner.normalize_text(raw_text)

                if text:
                    h = cleaner.content_hash(text)

                    yield {
                        "url": url,
                        "final_url": final_url,
                        "status_code": response.status_code,
                        "content_type": content_type,
                        "html": html,
                    }

                for next_url in self.extract_links(html, final_url):                    
                    if next_url not in seen and next_url not in queued:
 #                       print(f"Adding to queue: {next_url}")
                        queue.append(next_url)
                        queued.add(next_url)

            except requests.RequestException as error:
                print(f"Skipping {url}: {error}")

            finally:
                if self.delay_seconds:
                    time.sleep(self.delay_seconds)


    async def crawl_google_site(self, urls):
        print("crawl_google_site METHOD CALLED")
        print("URLs received:", urls)
        pages = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()

            for url in urls:

                print(f"Playwright crawling: {url}")

                await page.goto(
                    url,
                    wait_until="networkidle",
                    timeout=60000,
                )

                html = await page.content()
                print("HTML length:", len(html))


                pages.append(
                    {
                        "html": html,
                        "final_url": url,
                    }
                )

            await browser.close()
        print("Google pages returned:", len(pages))
        return pages                    