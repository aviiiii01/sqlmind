"""Tests for LLM provider adapters (no actual API calls — mocked)."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from sqlmind.llm.providers import (
    LLMMessage,
    LLMResponse,
    LangChainAdapter,
    make_provider,
    _parse_json_from_text,
)


class TestParseJsonFromText:
    def test_clean_json(self):
        result = _parse_json_from_text('{"sql": "SELECT 1", "confidence": 0.9}', dict)
        assert result["sql"] == "SELECT 1"

    def test_json_with_markdown_fence(self):
        text = '```json\n{"sql": "SELECT 1"}\n```'
        result = _parse_json_from_text(text, dict)
        assert result["sql"] == "SELECT 1"

    def test_json_embedded_in_text(self):
        text = 'Here is the result: {"sql": "SELECT 1", "confidence": 0.8} done.'
        result = _parse_json_from_text(text, dict)
        assert "sql" in result

    def test_invalid_json_returns_empty(self):
        result = _parse_json_from_text("not json at all", dict)
        assert result == {}


class TestMakeProvider:
    def test_passthrough_llm_provider(self):
        class MyLLM:
            def complete(self, messages, **kwargs):
                return LLMResponse(content="test")
            def complete_structured(self, messages, schema, **kwargs):
                return {"result": "test"}

        provider = make_provider(MyLLM())
        assert provider is not None

    def test_langchain_adapter_wrapping(self):
        """Test that make_provider wraps a LangChain model."""
        try:
            from langchain_core.language_models import BaseChatModel
            mock_llm = MagicMock(spec=BaseChatModel)
            provider = make_provider(mock_llm)
            assert isinstance(provider, LangChainAdapter)
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_invalid_object_raises(self):
        with pytest.raises(ValueError, match="Cannot use"):
            make_provider("not an LLM")


class TestLangChainAdapter:
    def test_complete(self):
        try:
            from langchain_core.language_models import BaseChatModel
        except ImportError:
            pytest.skip("langchain-core not installed")

        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "SELECT 1"
        mock_llm.invoke.return_value = mock_response

        adapter = LangChainAdapter(mock_llm)
        result = adapter.complete([LLMMessage(role="user", content="test")])
        assert result.content == "SELECT 1"
