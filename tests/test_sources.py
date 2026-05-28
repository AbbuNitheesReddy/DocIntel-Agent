"""Tests for the multi-source provider architecture."""

import pytest

from src.ingestion.sources.base import SourceProvider, SourceResult, quality_gate
from src.ingestion.sources.registry import available_sources, get_provider, search_sources


def test_quality_gate_rejects_short_content():
    assert quality_gate("too short") is False
    assert quality_gate("") is False


def test_quality_gate_accepts_substantive_content():
    content = " ".join(["word"] * 150)
    assert quality_gate(content) is True


def test_quality_gate_rejects_ad_heavy_content():
    ad_text = (
        "Subscribe to our newsletter and accept cookie policy. "
        "This is a sponsored content advertisement page. " * 10
    )
    assert quality_gate(ad_text) is False


def test_available_sources_lists_all_providers():
    sources = available_sources()
    names = [s["name"] for s in sources]
    assert "wikipedia" in names
    assert "arxiv" in names
    assert "github" in names
    assert "stackoverflow" in names
    assert "geeksforgeeks" in names


def test_get_provider_returns_provider_or_none():
    wiki = get_provider("wikipedia")
    assert wiki is not None
    assert wiki.name == "wikipedia"

    assert get_provider("nonexistent_source") is None


def test_get_provider_is_case_insensitive():
    assert get_provider("WIKIPEDIA") is not None
    assert get_provider("Arxiv") is not None


def test_source_result_dataclass():
    result = SourceResult(
        name="test",
        url="https://example.com",
        title="Test",
        content=" ".join(["word"] * 100),
    )
    assert result.name == "test"
    assert result.has_content is True


def test_source_result_no_content():
    result = SourceResult(name="test", url="https://example.com", title="Test")
    assert result.has_content is False


def test_search_sources_handles_invalid_source_names(monkeypatch):
    def _mock_search(self, query, max_results=3):
        return [SourceResult(name=self.name, url="https://x", title="T", content=" ".join(["w"] * 100))]

    from src.ingestion.sources.wikipedia import WikipediaProvider
    monkeypatch.setattr(WikipediaProvider, "search", _mock_search)

    results = search_sources("test query", sources=["invalid_source"])
    assert isinstance(results, dict)


def test_source_provider_is_abstract():
    with pytest.raises(TypeError):
        SourceProvider()
