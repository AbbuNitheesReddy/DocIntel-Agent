import logging
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.json_repair import extract_json
from src.agent.prompts import (
    AGENT_PLANNER_PROMPT,
    AGENT_SYNTHESIS_PROMPT,
    RAG_PROMPT,
    SYSTEM_PROMPT,
)
from src.config.settings import get_settings
from src.core.exceptions import AgentExecutionError
from src.llm.llm_engine import load_llm, load_planner_llm
from src.retrieval.retriever import (
    count_above_threshold,
    format_source,
    get_retriever,
    retrieve_with_scores,
)
from src.services.document_service import DocumentService
from src.services.session_service import SessionService

logger = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    answer: str
    sources: list[dict]
    mode: str
    iterations: int
    session_id: str


class ResearchAgent:
    """Bounded agentic orchestrator: plan -> retrieve(scored) -> fetch -> retrieve -> synthesize."""

    def __init__(
        self,
        document_service: DocumentService,
        session_service: SessionService,
    ):
        self.document_service = document_service
        self.session_service = session_service
        self.llm = load_llm()
        self.planner_llm = load_planner_llm()
        self.settings = get_settings()
        self._scraper_service = None

    @property
    def scraper_service(self):
        if self._scraper_service is None:
            from src.services.scraper_service import ScraperService
            self._scraper_service = ScraperService(self.document_service)
        return self._scraper_service

    def query(
        self,
        question: str,
        session_id: str | None = None,
        document_ids: list[str] | None = None,
        mode: str = "agent",
    ) -> AgentResponse:
        if not question.strip():
            raise AgentExecutionError("Question cannot be empty.")

        session_id = session_id or self.session_service.create_session()
        history = self._format_history(session_id)

        if mode == "rag":
            response = self._run_rag(question, history, document_ids)
        else:
            response = self._run_agent(question, history, document_ids)

        self.session_service.append(session_id, "user", question)
        self.session_service.append(session_id, "assistant", response.answer)
        response.session_id = session_id
        return response

    def _run_rag(self, question, history, document_ids):
        retriever = get_retriever(
            self.document_service.get_vector_store(),
            document_ids=document_ids,
        )
        docs = retriever.invoke(question)
        sources = [format_source(doc) for doc in docs]
        context = "\n\n".join(
            f"[{source['source']} p.{source.get('page')}] {doc.page_content}"
            for doc, source in zip(docs, sources)
        )
        prompt = RAG_PROMPT.format(
            context=context or "No relevant context found.",
            history=history or "None",
            question=question,
        )
        answer = self.llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        ).content
        return AgentResponse(
            answer=answer,
            sources=sources,
            mode="rag",
            iterations=1,
            session_id="",
        )

    def _run_agent(self, question, history, document_ids):
        """plan -> pre-retrieve(scored) -> fetch if weak -> re-retrieve -> synthesize.

        Retrieval always returns top-k regardless of scores. Scores only decide
        whether a web fetch is needed. Synthesizer sees scores and adapts confidence.
        """
        iterations = 0
        vector_store = self.document_service.get_vector_store()
        threshold = self.settings.retrieval_score_threshold

        # Step 1: Plan
        plan = self._plan_with_retry(question, history)
        iterations += 1

        search_query = plan.get("search_query") or question

        # Step 2: Pre-retrieve to see what we already have
        scored = retrieve_with_scores(
            vector_store, search_query, document_ids=document_ids
        )
        iterations += 1

        relevant_count = count_above_threshold(scored, threshold)
        evidence_is_weak = relevant_count < self.settings.min_relevant_docs

        web_queries = plan.get("web_queries") or []
        fetch_urls = plan.get("fetch_urls") or []
        sources_to_use = plan.get("sources") or []

        should_fetch = bool(plan.get("needs_web_fetch")) or evidence_is_weak

        if should_fetch:
            if not web_queries:
                web_queries = [question]
            if evidence_is_weak and not sources_to_use:
                sources_to_use = self._infer_sources(question)
                logger.info(
                    "Local evidence weak (%d/%d above %.2f); fetching from %s",
                    relevant_count,
                    len(scored),
                    threshold,
                    sources_to_use,
                )
            self._execute_multi_source_fetch(web_queries, sources_to_use, fetch_urls)
            iterations += 1

            scored = retrieve_with_scores(
                vector_store, search_query, document_ids=document_ids
            )
            iterations += 1
            relevant_count = count_above_threshold(scored, threshold)

        # Always pass top-k to the synthesizer, even if scores are low.
        # The synthesizer prompt is graduated by confidence below.
        unique_pairs = self._dedupe_scored([(doc, sc) for doc, sc in scored])
        unique_docs = [doc for doc, _ in unique_pairs]
        sources = [format_source(doc) for doc in unique_docs]

        if not unique_docs:
            answer = (
                "No documents are indexed yet and web fetches returned nothing. "
                "Try uploading a PDF or indexing a URL first."
            )
            iterations += 1
            return AgentResponse(
                answer=answer,
                sources=[],
                mode="agent",
                iterations=iterations,
                session_id="",
            )

        evidence_blocks = []
        for (doc, score), source in zip(unique_pairs, sources):
            tag = self._confidence_tag(score)
            evidence_blocks.append(
                f"[{tag} | {source['source']} p.{source.get('page')}] {doc.page_content}"
            )
        evidence = "\n\n".join(evidence_blocks)

        confidence = self._overall_confidence(unique_pairs, threshold)

        synthesis_prompt = AGENT_SYNTHESIS_PROMPT.format(
            question=question,
            history=history or "None",
            evidence=evidence,
            confidence=confidence,
        )
        answer = self.llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=synthesis_prompt),
            ]
        ).content
        iterations += 1

        return AgentResponse(
            answer=answer,
            sources=sources,
            mode="agent",
            iterations=iterations,
            session_id="",
        )

    @staticmethod
    def _confidence_tag(score: float) -> str:
        """Score buckets calibrated for cosine-normalized embeddings (Chroma v2)."""
        if score >= 0.55:
            return "HIGH"
        if score >= 0.30:
            return "MEDIUM"
        if score >= 0.10:
            return "LOW"
        return "VERY_LOW"

    @staticmethod
    def _overall_confidence(pairs: list, threshold: float) -> str:
        if not pairs:
            return "NONE"
        top = max(score for _, score in pairs)
        above = sum(1 for _, s in pairs if s >= threshold)
        if top >= 0.55 and above >= 2:
            return "HIGH"
        if top >= 0.30 and above >= 1:
            return "MEDIUM"
        if top >= 0.10:
            return "LOW"
        return "VERY_LOW"

    def _execute_multi_source_fetch(
        self,
        queries: list[str],
        sources: list[str],
        fetch_urls: list[str],
    ) -> None:
        """Fetch from multiple sources and index the results."""
        for query in queries[:3]:
            try:
                results = self.scraper_service.search_and_ingest(
                    query,
                    sources=sources if sources else None,
                    max_per_source=2,
                )
                logger.info(
                    "Multi-source fetch for '%s' (sources=%s) -> %d documents",
                    query,
                    sources or "ALL",
                    len(results),
                )
            except Exception as exc:
                logger.warning("Multi-source fetch failed for '%s': %s", query, exc)

        for url in fetch_urls[:3]:
            try:
                self.scraper_service.scrape_single_url(url)
                logger.info("Agent fetched URL: %s", url)
            except Exception as exc:
                logger.warning("URL fetch failed for '%s': %s", url, exc)

    @staticmethod
    def _infer_sources(question: str) -> list[str]:
        """Backup source picker if the planner failed to choose."""
        q = question.lower()
        coding_signals = ("how do i", "how to implement", "python", "javascript",
                          "java ", "c++", "code", "example", "function", "class",
                          "library", "framework", "debug", "error", "exception")
        research_signals = ("latest research", "paper", "arxiv", "study", "novel",
                            "state of the art", "sota", "model", "transformer",
                            "neural network", "machine learning", "deep learning")
        algo_signals = ("algorithm", "data structure", "sort", "quicksort", "merge sort",
                        "binary search", "graph", "tree", "complexity", "big o")
        repo_signals = ("repository", "repo", "github", "open source", "open-source")

        if any(s in q for s in coding_signals):
            return ["stackoverflow", "geeksforgeeks", "github"]
        if any(s in q for s in algo_signals):
            return ["geeksforgeeks", "wikipedia"]
        if any(s in q for s in research_signals):
            return ["arxiv", "wikipedia"]
        if any(s in q for s in repo_signals):
            return ["github", "stackoverflow"]
        return ["wikipedia", "stackoverflow", "geeksforgeeks"]

    def _plan_with_retry(self, question: str, history: str) -> dict:
        planner_prompt = AGENT_PLANNER_PROMPT.format(
            question=question,
            history=history or "None",
        )
        max_retries = self.settings.planner_json_retries

        for attempt in range(1 + max_retries):
            raw = self.planner_llm.invoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=planner_prompt),
                ]
            ).content

            plan = extract_json(raw, question)
            if "needs_search" in plan:
                return plan

            if attempt < max_retries:
                logger.warning(
                    "Planner JSON parse failed (attempt %d/%d), retrying...",
                    attempt + 1,
                    1 + max_retries,
                )

        logger.warning("All planner attempts failed; falling back to multi-source search.")
        return {
            "needs_search": True,
            "search_query": question,
            "needs_web_fetch": True,
            "web_queries": [question],
            "sources": self._infer_sources(question),
            "fetch_urls": [],
            "reasoning": "Fallback after JSON parse failures.",
        }

    def _format_history(self, session_id: str) -> str:
        messages = self.session_service.get_history(session_id)
        lines: list[str] = []
        for message in messages[-6:]:
            lines.append(f"{message.role}: {message.content}")
        return "\n".join(lines)

    @staticmethod
    def _dedupe_scored(pairs):
        """Dedupe (doc, score) pairs by content prefix + source URL.

        Keeps the highest-scoring instance when duplicates are found.
        """
        best: dict = {}
        for doc, score in pairs:
            content_key = doc.page_content[:200].strip()
            source_url = doc.metadata.get("source", "")
            key = (source_url, content_key)
            existing = best.get(key)
            if existing is None or score > existing[1]:
                best[key] = (doc, score)
        return list(best.values())
