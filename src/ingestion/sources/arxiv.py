"""arXiv provider using the public Atom feed API."""

from __future__ import annotations

import logging
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import requests

from src.ingestion.sources.base import SourceProvider, SourceResult

logger = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class ArxivProvider(SourceProvider):
    name = "arxiv"
    description = "Academic research papers in CS, ML, physics, math"

    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        try:
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }
            resp = requests.get(ARXIV_API, params=params, timeout=15)
            resp.raise_for_status()

            root = ET.fromstring(resp.text)
            results = []
            for entry in root.findall("atom:entry", ATOM_NS)[:max_results]:
                title_el = entry.find("atom:title", ATOM_NS)
                summary_el = entry.find("atom:summary", ATOM_NS)
                id_el = entry.find("atom:id", ATOM_NS)
                if not all([title_el is not None, summary_el is not None, id_el is not None]):
                    continue

                title = (title_el.text or "").strip()
                summary = (summary_el.text or "").strip()
                arxiv_url = (id_el.text or "").strip()

                authors = []
                for author in entry.findall("atom:author/atom:name", ATOM_NS):
                    if author.text:
                        authors.append(author.text.strip())

                content_parts = []
                if title:
                    content_parts.append(f"Title: {title}")
                if authors:
                    content_parts.append(f"Authors: {', '.join(authors)}")
                if summary:
                    content_parts.append(f"\nAbstract:\n{summary}")

                results.append(
                    SourceResult(
                        name=self.name,
                        url=arxiv_url,
                        title=title,
                        content="\n".join(content_parts),
                        snippet=summary[:200],
                        source_type="research_paper",
                    )
                )
            return results
        except Exception as exc:
            logger.warning("arXiv search failed for '%s': %s", query, exc)
            return []
