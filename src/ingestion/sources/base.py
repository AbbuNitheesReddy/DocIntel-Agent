"""Base abstractions for knowledge source providers.

Each provider implements `search(query) -> list[SourceResult]`.
The orchestrator/scraper consumes results uniformly regardless of source type.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


@dataclass
class SourceResult:
    """One result from a source provider. Either has a URL to scrape, or pre-fetched content."""

    name: str
    url: str
    title: str
    content: str = ""
    snippet: str = ""
    source_type: str = "web"
    fetched_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def has_content(self) -> bool:
        return bool(self.content and len(self.content.split()) >= 30)


class SourceProvider(ABC):
    """Base class for all knowledge source providers."""

    name: str = "base"
    description: str = ""
    requires_api_key: bool = False

    @abstractmethod
    def search(self, query: str, max_results: int = 3) -> list[SourceResult]:
        """Return search results for the given query."""
        raise NotImplementedError

    @property
    def is_available(self) -> bool:
        """Check whether this provider can be used (e.g. API key set)."""
        return True

    def __repr__(self) -> str:
        return f"<SourceProvider name={self.name}>"


def quality_gate(content: str, min_words: int = 100) -> bool:
    """Reject obviously low-quality content before ingestion."""
    if not content:
        return False

    word_count = len(content.split())
    if word_count < min_words:
        return False

    ad_keywords = [
        "cookie policy",
        "subscribe to our newsletter",
        "advertisement",
        "sponsored content",
        "404 not found",
        "page not found",
    ]
    lower = content.lower()
    ad_hits = sum(1 for kw in ad_keywords if kw in lower)
    if ad_hits >= 3:
        return False

    return True
