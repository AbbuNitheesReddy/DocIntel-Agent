"""GeeksforGeeks provider using DuckDuckGo site-restricted search + direct scrape.

GFG has heavy ads and inconsistent HTML. We use DDG to find URLs, then the
existing scraper extracts main content with quality gating.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import quote_plus, urlparse

import requests
from bs4 import BeautifulSoup

from src.ingestion.sources.base import SourceProvider, SourceResult

logger = logging.getLogger(__name__)

DDG_HTML = "https://html.duckduckgo.com/html/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


class GeeksForGeeksProvider(SourceProvider):
    name = "geeksforgeeks"
    description = "Programming tutorials and CS concepts from GeeksforGeeks"

    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        urls = _ddg_site_search(query, "geeksforgeeks.org", max_results)
        results = []
        from src.ingestion.web_scraper import scrape_url, ScrapeError

        for url in urls[:max_results]:
            try:
                page = scrape_url(url)
                content = _clean_gfg_content(page.content)
                if not content or len(content.split()) < 100:
                    continue
                results.append(
                    SourceResult(
                        name=self.name,
                        url=url,
                        title=page.title,
                        content=content,
                        snippet=content[:200],
                        source_type="tutorial",
                    )
                )
            except ScrapeError as exc:
                logger.debug("GFG scrape failed for %s: %s", url, exc.reason)
            except Exception as exc:
                logger.warning("GFG unexpected error for %s: %s", url, exc)
        return results


def _ddg_site_search(query: str, site: str, max_results: int) -> list[str]:
    """Use DuckDuckGo HTML endpoint to find URLs for a site-restricted query."""
    try:
        full_query = f"site:{site} {query}"
        resp = requests.post(
            DDG_HTML,
            data={"q": full_query, "kl": "us-en"},
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        urls = []
        for link in soup.find_all("a", class_="result__url"):
            href = link.get("href", "").strip()
            if href:
                urls.append(_normalize_ddg_url(href))

        for link in soup.find_all("a", class_="result__a"):
            href = link.get("href", "").strip()
            normalized = _normalize_ddg_url(href)
            if normalized and site in urlparse(normalized).netloc and normalized not in urls:
                urls.append(normalized)

        filtered = [u for u in urls if site in urlparse(u).netloc]
        return filtered[:max_results]
    except Exception as exc:
        logger.warning("DDG site search failed for site:%s %s: %s", site, query, exc)
        return []


def _normalize_ddg_url(href: str) -> str:
    if not href:
        return ""
    if not href.startswith("http"):
        if "://" in href:
            href = "https" + href[href.index("://"):]
        elif href.startswith("//"):
            href = "https:" + href
        else:
            return ""
    return href.split("?")[0] if "?" in href and "duckduckgo" in href else href


def _clean_gfg_content(text: str) -> str:
    """Remove GFG ad boilerplate and navigation noise."""
    if not text:
        return ""
    patterns_to_drop = [
        r"Improve\s+Article",
        r"Save\s+Article",
        r"Like\s+Article",
        r"Practice\s+with\s+GFG",
        r"Sign\s+up\s+for.*?newsletter",
        r"Subscribe\s+to.*?premium",
        r"Cookie\s+Policy",
        r"Privacy\s+Policy",
    ]
    cleaned = text
    for pattern in patterns_to_drop:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
