"""Central registry for source providers.

Sources are registered by name and selected at runtime based on:
- explicit user/agent choice
- planner LLM recommendation
- question-type heuristics
"""

from __future__ import annotations

import logging
from functools import lru_cache

from src.ingestion.sources.arxiv import ArxivProvider
from src.ingestion.sources.base import SourceProvider, SourceResult
from src.ingestion.sources.geeksforgeeks import GeeksForGeeksProvider
from src.ingestion.sources.github import GitHubProvider
from src.ingestion.sources.stackexchange import StackExchangeProvider
from src.ingestion.sources.wikipedia import WikipediaProvider

logger = logging.getLogger(__name__)


@lru_cache
def _provider_registry() -> dict[str, SourceProvider]:
    providers: dict[str, SourceProvider] = {
        "wikipedia": WikipediaProvider(),
        "arxiv": ArxivProvider(),
        "github": GitHubProvider(),
        "stackoverflow": StackExchangeProvider(),
        "geeksforgeeks": GeeksForGeeksProvider(),
    }
    return providers


def available_sources() -> list[dict]:
    """Return metadata for all registered providers."""
    return [
        {
            "name": p.name,
            "description": p.description,
            "available": p.is_available,
        }
        for p in _provider_registry().values()
    ]


def get_provider(name: str) -> SourceProvider | None:
    return _provider_registry().get(name.lower())


def search_sources(
    query: str,
    sources: list[str] | None = None,
    max_results_per_source: int = 3,
) -> dict[str, list[SourceResult]]:
    """Search across multiple providers in sequence. Failures isolated per source."""
    registry = _provider_registry()
    if not sources:
        target = list(registry.keys())
    else:
        target = [s.lower() for s in sources if s.lower() in registry]
        if not target:
            target = list(registry.keys())

    results: dict[str, list[SourceResult]] = {}
    for source_name in target:
        provider = registry[source_name]
        if not provider.is_available:
            logger.info("Skipping %s — not available", source_name)
            continue
        try:
            source_results = provider.search(query, max_results=max_results_per_source)
            if source_results:
                results[source_name] = source_results
                logger.info("Source '%s' returned %d results for '%s'", source_name, len(source_results), query)
        except Exception as exc:
            logger.warning("Source '%s' failed for query '%s': %s", source_name, query, exc)

    return results
