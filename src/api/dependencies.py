from functools import lru_cache

from src.agent.orchestrator import ResearchAgent
from src.services.document_service import DocumentService
from src.services.scraper_service import ScraperService
from src.services.session_service import SessionService


@lru_cache
def get_document_service() -> DocumentService:
    return DocumentService()


@lru_cache
def get_session_service() -> SessionService:
    return SessionService()


def get_research_agent() -> ResearchAgent:
    return ResearchAgent(
        document_service=get_document_service(),
        session_service=get_session_service(),
    )


def get_scraper_service() -> ScraperService:
    return ScraperService(document_service=get_document_service())
