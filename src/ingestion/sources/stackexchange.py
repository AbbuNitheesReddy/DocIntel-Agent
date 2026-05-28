"""Stack Exchange provider using the public Stack Exchange API v2.3.

Default site is Stack Overflow. No API key needed for low-volume use (300 req/day per IP).
"""

from __future__ import annotations

import logging
import html

import requests

from src.ingestion.sources.base import SourceProvider, SourceResult

logger = logging.getLogger(__name__)

SE_SEARCH = "https://api.stackexchange.com/2.3/search/advanced"
SE_QUESTION = "https://api.stackexchange.com/2.3/questions/{ids}"


class StackExchangeProvider(SourceProvider):
    name = "stackoverflow"
    description = "Programming Q&A from Stack Overflow / Stack Exchange"

    def __init__(self, site: str = "stackoverflow"):
        self.site = site

    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        try:
            params = {
                "order": "desc",
                "sort": "relevance",
                "q": query,
                "site": self.site,
                "pagesize": max_results,
                "filter": "withbody",
            }
            resp = requests.get(SE_SEARCH, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            results = []
            for item in data.get("items", [])[:max_results]:
                title = html.unescape(item.get("title", ""))
                body = self._strip_html(item.get("body", ""))
                qid = item.get("question_id")
                url = item.get("link", "")

                answers_text = self._fetch_top_answer(qid) if qid else ""

                content_parts = [
                    f"Question: {title}",
                    f"\n{body[:3000]}" if body else "",
                ]
                if answers_text:
                    content_parts.append(f"\nTop Answer:\n{answers_text[:3000]}")

                results.append(
                    SourceResult(
                        name=self.name,
                        url=url,
                        title=title,
                        content="\n".join(filter(None, content_parts)),
                        snippet=body[:200],
                        source_type="qa_thread",
                    )
                )
            return results
        except Exception as exc:
            logger.warning("Stack Exchange search failed for '%s': %s", query, exc)
            return []

    def _fetch_top_answer(self, question_id: int) -> str:
        try:
            url = f"https://api.stackexchange.com/2.3/questions/{question_id}/answers"
            params = {
                "order": "desc",
                "sort": "votes",
                "site": self.site,
                "filter": "withbody",
                "pagesize": 1,
            }
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code != 200:
                return ""
            data = resp.json()
            items = data.get("items", [])
            if not items:
                return ""
            return self._strip_html(items[0].get("body", ""))
        except Exception:
            return ""

    @staticmethod
    def _strip_html(text: str) -> str:
        from bs4 import BeautifulSoup
        return BeautifulSoup(text, "lxml").get_text(separator="\n", strip=True)
