import pytest
from fastapi.testclient import TestClient

from src.core.exceptions import InvalidDocumentError
from src.services.document_service import DocumentService
from src.services.session_service import SessionService


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "vectorstore"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:32b")
    monkeypatch.setenv("LLM_API_KEY", "ollama")

    from src.api import dependencies
    from src.config import settings
    from src.llm import llm_engine

    dependencies.get_document_service.cache_clear()
    dependencies.get_session_service.cache_clear()
    settings.get_settings.cache_clear()
    llm_engine.load_llm.cache_clear()
    llm_engine.load_planner_llm.cache_clear()

    from src.api.main import create_app

    return TestClient(create_app())


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["app"] == "DocIntel Agent"
    assert payload["llm_model"] == "qwen2.5:32b"


def test_create_session(client):
    response = client.post("/sessions")
    assert response.status_code == 200
    assert "session_id" in response.json()


def test_upload_rejects_non_pdf(client):
    files = {"file": ("notes.txt", b"hello world", "text/plain")}
    response = client.post("/documents/upload", files=files)
    assert response.status_code == 400


def test_session_service_memory():
    service = SessionService()
    session_id = service.create_session()
    service.append(session_id, "user", "What is RAG?")
    history = service.get_history(session_id)
    assert len(history) == 1
    assert history[0].content == "What is RAG?"


def test_document_service_validates_size(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "vectorstore"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("LLM_API_KEY", "ollama")

    from src.config.settings import get_settings

    get_settings.cache_clear()

    service = DocumentService()
    oversized = b"0" * (2 * 1024 * 1024)
    with pytest.raises(InvalidDocumentError):
        service.ingest_pdf("large.pdf", oversized)
