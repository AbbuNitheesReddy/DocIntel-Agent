import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from langchain_core.documents import Document

from src.config.settings import get_settings
from src.ingestion.sources import SourceResult, search_sources
from src.ingestion.sources.base import quality_gate
from src.ingestion.web_scraper import (
    ScrapeError,
    ScrapedPage,
    scrape_sitemap,
    scrape_url,
)
from src.preprocessing.text_chunker import chunk_documents
from src.services.document_service import DocumentRecord, DocumentService
from src.vectorstore.chroma_store import add_documents

logger = logging.getLogger(__name__)


@dataclass
class ScrapeResult:
    document_id: str
    url: str
    title: str
    source: str
    word_count: int
    chunk_count: int
    scraped_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ScraperService:
    """Orchestrates multi-source web ingestion -> chunking -> vector store."""

    def __init__(self, document_service: DocumentService):
        self.document_service = document_service
        self.settings = get_settings()

    def scrape_single_url(self, url: str) -> ScrapeResult:
        """Scrape a specific URL and index it. Bypasses quality gate (user-explicit)."""
        page = scrape_url(url)
        result = self._ingest_text(
            url=page.url,
            title=page.title,
            content=page.content,
            source_name="direct_url",
            apply_quality_gate=False,
        )
        if result is None:
            raise ScrapeError(url, "Page had no extractable content")
        return result

    def scrape_website(
        self, base_url: str, max_pages: int | None = None
    ) -> list[ScrapeResult]:
        pages = scrape_sitemap(base_url, max_pages=max_pages)
        results: list[ScrapeResult] = []
        for page in pages:
            try:
                results.append(
                    self._ingest_text(
                        url=page.url,
                        title=page.title,
                        content=page.content,
                        source_name="website_crawl",
                    )
                )
            except Exception as exc:
                logger.warning("Failed to ingest %s: %s", page.url, exc)
        return results

    def scrape_batch_urls(self, urls: list[str]) -> list[ScrapeResult]:
        results = []
        for url in urls:
            try:
                results.append(self.scrape_single_url(url))
            except Exception as exc:
                logger.warning("Failed to scrape %s: %s", url, exc)
        return results

    def search_and_ingest(
        self,
        query: str,
        sources: list[str] | None = None,
        max_per_source: int = 2,
    ) -> list[ScrapeResult]:
        """Search across multiple providers and ingest their results.

        sources=None or [] -> use all available providers.
        """
        source_results = search_sources(
            query, sources=sources, max_results_per_source=max_per_source
        )

        all_ingested: list[ScrapeResult] = []
        for source_name, items in source_results.items():
            for item in items:
                try:
                    content = item.content
                    if not content:
                        content = self._fetch_content_for_url(item.url)
                    if not content:
                        continue

                    result = self._ingest_text(
                        url=item.url,
                        title=item.title,
                        content=content,
                        source_name=source_name,
                    )
                    if result:
                        all_ingested.append(result)
                except Exception as exc:
                    logger.warning(
                        "Ingest failed for %s (source=%s): %s",
                        item.url,
                        source_name,
                        exc,
                    )
        return all_ingested

    def scrape_with_wikipedia(self, query: str, max_pages: int = 3) -> list[ScrapeResult]:
        """Backward-compatible helper that searches only Wikipedia."""
        return self.search_and_ingest(
            query, sources=["wikipedia"], max_per_source=max_pages
        )

    @staticmethod
    def _fetch_content_for_url(url: str) -> str:
        """If a SourceResult only has a URL, fetch the page content."""
        try:
            page = scrape_url(url)
            return page.content
        except ScrapeError as exc:
            logger.debug("Could not fetch %s: %s", url, exc.reason)
            return ""

    def _ingest_text(
        self,
        url: str,
        title: str,
        content: str,
        source_name: str,
        apply_quality_gate: bool = True,
    ) -> ScrapeResult | None:
        """Apply quality gate, chunk, embed, and register the document."""
        if apply_quality_gate and not quality_gate(content):
            logger.info(
                "Quality gate rejected %s (source=%s, words=%d)",
                url,
                source_name,
                len(content.split()) if content else 0,
            )
            return None

        if not content or len(content.split()) < 20:
            return None

        document_id = str(uuid.uuid4())
        doc = Document(
            page_content=content,
            metadata={
                "document_id": document_id,
                "source": url,
                "title": title,
                "type": "web",
                "provider": source_name,
            },
        )

        chunks = chunk_documents([doc])
        chunk_count = add_documents(self.document_service.get_vector_store(), chunks)

        record = DocumentRecord(
            document_id=document_id,
            filename=f"[{source_name}] {title[:80]}",
            page_count=1,
            chunk_count=chunk_count,
        )
        self.document_service.registry.register(record)

        word_count = len(content.split())
        logger.info(
            "Ingested %s from %s (%d words, %d chunks)",
            url,
            source_name,
            word_count,
            chunk_count,
        )

        return ScrapeResult(
            document_id=document_id,
            url=url,
            title=title,
            source=source_name,
            word_count=word_count,
            chunk_count=chunk_count,
        )
