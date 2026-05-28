import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config.settings import get_settings

logger = logging.getLogger(__name__)


def get_retriever(
    vector_store: Chroma,
    document_ids: list[str] | None = None,
) -> BaseRetriever:
    """Legacy retriever — kept for RAG mode (top-k without score filtering)."""
    settings = get_settings()
    search_kwargs: dict = {"k": settings.retrieval_top_k}
    if document_ids:
        search_kwargs["filter"] = {"document_id": {"$in": document_ids}}
    return vector_store.as_retriever(search_kwargs=search_kwargs)


def retrieve_with_scores(
    vector_store: Chroma,
    query: str,
    document_ids: list[str] | None = None,
    k: int | None = None,
) -> list[tuple[Document, float]]:
    """Return top-k docs with normalized relevance scores.

    Does NOT filter — caller decides what to do with low scores.
    Higher score = more relevant. Range typically [-0.4, 1.0] for all-MiniLM-L6-v2.
    """
    settings = get_settings()
    k = k or settings.retrieval_top_k

    kwargs: dict = {"k": k}
    if document_ids:
        kwargs["filter"] = {"document_id": {"$in": document_ids}}

    try:
        scored = vector_store.similarity_search_with_relevance_scores(query, **kwargs)
    except Exception as exc:
        logger.warning("Scored retrieval failed (%s), falling back to plain top-k.", exc)
        docs = vector_store.similarity_search(query, **kwargs)
        return [(doc, 0.5) for doc in docs]

    results = [(doc, float(score) if score is not None else 0.0) for doc, score in scored]
    if results:
        top_score = max(s for _, s in results)
        above = sum(1 for _, s in results if s >= settings.retrieval_score_threshold)
        logger.info(
            "Retrieval for '%s': top_score=%.3f, %d/%d above threshold %.2f",
            query[:80],
            top_score,
            above,
            len(results),
            settings.retrieval_score_threshold,
        )
    return results


def count_above_threshold(
    scored: list[tuple[Document, float]],
    threshold: float | None = None,
) -> int:
    settings = get_settings()
    t = threshold if threshold is not None else settings.retrieval_score_threshold
    return sum(1 for _, score in scored if score >= t)


def format_source(doc) -> dict:
    metadata = doc.metadata or {}
    return {
        "document_id": metadata.get("document_id", "unknown"),
        "source": metadata.get("source", "unknown"),
        "page": metadata.get("page"),
        "provider": metadata.get("provider", "local"),
        "excerpt": doc.page_content[:400],
    }
