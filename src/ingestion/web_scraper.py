import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import quote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Comment

from src.config.settings import get_settings

logger = logging.getLogger(__name__)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}


@dataclass
class ScrapedPage:
    url: str
    title: str
    content: str
    word_count: int
    scraped_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ScrapeError(Exception):
    """Raised when a URL cannot be scraped after all retries."""

    def __init__(self, url: str, reason: str):
        self.url = url
        self.reason = reason
        super().__init__(f"Failed to scrape {url}: {reason}")


def scrape_url(url: str) -> ScrapedPage:
    """Fetch a URL and extract clean text. Retries with browser headers on 403."""
    settings = get_settings()

    for attempt, headers in enumerate(
        [
            {"User-Agent": settings.scraper_user_agent},
            _BROWSER_HEADERS,
        ]
    ):
        try:
            response = requests.get(
                url, headers=headers, timeout=settings.scraper_timeout, allow_redirects=True
            )
            if response.status_code == 403 and attempt == 0:
                logger.info("Got 403 for %s, retrying with browser headers...", url)
                time.sleep(1)
                continue
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            return _extract_page(url, response.text)
        except requests.exceptions.HTTPError as exc:
            if attempt == 0 and exc.response is not None and exc.response.status_code == 403:
                continue
            raise ScrapeError(url, f"HTTP {exc.response.status_code if exc.response else 'unknown'}") from exc
        except requests.exceptions.RequestException as exc:
            raise ScrapeError(url, str(exc)) from exc

    raise ScrapeError(url, "403 Forbidden — site blocks automated requests")


def scrape_wikipedia(query: str, max_pages: int = 3) -> list[ScrapedPage]:
    """Search Wikipedia and scrape the top result pages for a query."""
    pages: list[ScrapedPage] = []
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php"
            f"?action=opensearch&search={quote(query)}&limit={max_pages}&format=json"
        )
        resp = requests.get(search_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        urls = data[3] if len(data) > 3 else []

        for url in urls[:max_pages]:
            try:
                page = scrape_url(url)
                if page.word_count >= 50:
                    pages.append(page)
                    logger.info("Wikipedia: scraped %s (%d words)", url, page.word_count)
            except (ScrapeError, Exception) as exc:
                logger.warning("Wikipedia scrape failed for %s: %s", url, exc)
    except Exception as exc:
        logger.warning("Wikipedia search failed for '%s': %s", query, exc)

    return pages


def _extract_page(url: str, html: str) -> ScrapedPage:
    """Parse HTML and extract clean text content."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.find("div", class_=re.compile(r"content|post|article|entry", re.I))
        or soup.body
        or soup
    )

    text = main_content.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    return ScrapedPage(
        url=url,
        title=title or urlparse(url).netloc,
        content=text,
        word_count=len(text.split()),
    )


def scrape_sitemap(base_url: str, max_pages: int | None = None) -> list[ScrapedPage]:
    """Crawl pages from a site, starting with sitemap.xml then falling back to link discovery."""
    settings = get_settings()
    limit = max_pages or settings.scraper_max_pages
    visited: set[str] = set()
    pages: list[ScrapedPage] = []
    domain = urlparse(base_url).netloc

    seed_urls = _discover_from_sitemap(base_url, limit)
    if not seed_urls:
        seed_urls = [base_url]

    queue = list(seed_urls)

    while queue and len(pages) < limit:
        url = queue.pop(0)
        normalized = _normalize_url(url)
        if normalized in visited:
            continue
        visited.add(normalized)

        try:
            page = scrape_url(url)
            if page.word_count < 30:
                continue
            pages.append(page)
            logger.info("Scraped %s (%d words)", url, page.word_count)

            if len(pages) < limit:
                new_links = _extract_links(url, domain)
                for link in new_links:
                    if _normalize_url(link) not in visited:
                        queue.append(link)

            time.sleep(1)
        except (ScrapeError, Exception) as exc:
            logger.warning("Failed to scrape %s: %s", url, exc)

    return pages


def _discover_from_sitemap(base_url: str, limit: int) -> list[str]:
    """Try sitemap.xml for URL discovery."""
    settings = get_settings()
    sitemap_url = urljoin(base_url, "/sitemap.xml")
    try:
        resp = requests.get(
            sitemap_url,
            headers={"User-Agent": settings.scraper_user_agent},
            timeout=10,
        )
        if resp.status_code != 200:
            return []

        import xml.etree.ElementTree as ET

        root = ET.fromstring(resp.text)
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        urls = [
            loc.text
            for loc in root.findall(".//sm:loc", ns)
            if loc.text
        ]
        return urls[:limit]
    except Exception:
        return []


def _extract_links(page_url: str, domain: str) -> list[str]:
    """Extract same-domain links from a page."""
    settings = get_settings()
    try:
        resp = requests.get(
            page_url,
            headers=_BROWSER_HEADERS,
            timeout=10,
        )
        soup = BeautifulSoup(resp.text, "lxml")
        links = []
        for a_tag in soup.find_all("a", href=True):
            href = urljoin(page_url, a_tag["href"])
            parsed = urlparse(href)
            if parsed.netloc == domain and parsed.scheme in ("http", "https"):
                clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if not any(
                    clean.endswith(ext)
                    for ext in (".pdf", ".png", ".jpg", ".gif", ".zip", ".css", ".js")
                ):
                    links.append(clean)
        return links[:50]
    except Exception:
        return []


def _normalize_url(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
