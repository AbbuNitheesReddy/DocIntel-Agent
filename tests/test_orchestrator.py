"""Tests for JSON extraction/repair logic — no LLM or Chroma dependency."""

from src.agent.json_repair import extract_json


class TestExtractJson:
    def test_valid_json(self):
        raw = '{"needs_search": true, "search_query": "test", "reasoning": "ok"}'
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True
        assert result["search_query"] == "test"

    def test_json_in_markdown_block(self):
        raw = '```json\n{"needs_search": true, "search_query": "q"}\n```'
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True

    def test_json_with_trailing_comma(self):
        raw = '{"needs_search": true, "search_query": "q",}'
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True

    def test_json_with_python_booleans(self):
        raw = '{"needs_search": True, "search_query": "q"}'
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True

    def test_garbage_input_falls_back(self):
        raw = "I think we should search for documents about AI."
        result = extract_json(raw, "my question")
        assert result["needs_search"] is True
        assert result["search_query"] == "my question"

    def test_json_with_surrounding_text(self):
        raw = 'Here is my plan:\n{"needs_search": true, "search_query": "q"}\nDone.'
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True

    def test_single_quotes_repaired(self):
        raw = "{'needs_search': true, 'search_query': 'hello world'}"
        result = extract_json(raw, "fallback")
        assert result["needs_search"] is True
        assert result["search_query"] == "hello world"

    def test_empty_string_falls_back(self):
        result = extract_json("", "my question")
        assert result["needs_search"] is True
        assert result["search_query"] == "my question"
