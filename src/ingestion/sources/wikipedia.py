"""Wikipedia provider using the OpenSearch API."""

from __future__ import annotations

import logging
from urllib.parse import quote

import requests

from src.ingestion.sources.base import SourceProvider, SourceResult

logger = logging.getLogger(__name__)

OPENSEARCH_URL = "https://en.wikipedia.org/w/api.php"

# Wikipedia requires a descriptive User-Agent per their robot policy.
# https://meta.wikimedia.org/wiki/User-Agent_policy
WIKIPEDIA_HEADERS = {
    "User-Agent": "DocIntelAgent/2.0 (https://github.com/AbbuNitheesReddy/DocIntel-Agent; agentic-rag-research)",
    "Accept": "application/json",
}


class WikipediaProvider(SourceProvider):
    name = "wikipedia"
    description = "General encyclopedic knowledge from Wikipedia"

    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        try:
            params = {
                "action": "opensearch",
                "search": query,
                "limit": max_results,
                "format": "json",
            }
            resp = requests.get(
                OPENSEARCH_URL,
                params=params,
                headers=WIKIPEDIA_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()

            titles = data[1] if len(data) > 1 else []
            descriptions = data[2] if len(data) > 2 else []
            urls = data[3] if len(data) > 3 else []

            results = []
            for i, url in enumerate(urls[:max_results]):
                title = titles[i] if i < len(titles) else url
                snippet = descriptions[i] if i < len(descriptions) else ""
                results.append(
                    SourceResult(
                        name=self.name,
                        url=url,
                        title=title,
                        snippet=snippet,
                        source_type="encyclopedia",
                    )
                )
            return results
        except Exception as exc:
            logger.warning("Wikipedia search failed for '%s': %s", query, exc)
            return []
