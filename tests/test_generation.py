"""
test_generation.py
------------------
Unit tests for the generation layer.
Mocks the AzureOpenAI client — no real API calls, no token spend.

Run with:
  pytest tests/test_generation.py -v
"""

from unittest.mock import MagicMock, patch

import pytest

from src.generation.generator import GenerationResult, generate_answer
from src.generation.prompt_templates import build_context_block, build_messages
from src.retrieval.searcher import RetrievedChunk


def _make_chunk(content: str, source: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(id="test_0", content=content, source=source, score=score)


def _make_openai_response(content: str, prompt_tokens: int = 200, completion_tokens: int = 100):
    """Build a minimal mock that looks like an AzureOpenAI chat completion response."""
    mock = MagicMock()
    mock.choices[0].message.content = content
    mock.usage.prompt_tokens = prompt_tokens
    mock.usage.completion_tokens = completion_tokens
    mock.usage.total_tokens = prompt_tokens + completion_tokens
    return mock


class TestBuildContextBlock:
    def test_formats_chunks_with_source_labels(self):
        chunks = [
            _make_chunk("Reset in Settings.", "guide.pdf"),
            _make_chunk("Click Security tab.", "faq.pdf"),
        ]
        context = build_context_block(chunks)
        assert "[1] Source: guide.pdf" in context
        assert "[2] Source: faq.pdf" in context
        assert "Reset in Settings." in context

    def test_empty_chunks_returns_empty_string(self):
        assert build_context_block([]) == ""

    def test_chunks_separated_by_divider(self):
        chunks = [_make_chunk("A", "a.pdf"), _make_chunk("B", "b.pdf")]
        context = build_context_block(chunks)
        assert "---" in context


class TestBuildMessages:
    def test_returns_system_and_user_messages(self):
        chunks = [_make_chunk("Some context.", "doc.pdf")]
        messages = build_messages("What is X?", chunks)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_system_message_contains_context(self):
        chunks = [_make_chunk("The answer is 42.", "math.pdf")]
        messages = build_messages("What is the answer?", chunks)
        assert "The answer is 42." in messages[0]["content"]

    def test_user_message_contains_question(self):
        chunks = [_make_chunk("ctx", "doc.pdf")]
        messages = build_messages("How do I log in?", chunks)
        assert "How do I log in?" in messages[1]["content"]


class TestGenerateAnswer:
    def test_returns_generation_result(self):
        chunks = [_make_chunk("Password reset is in Settings.", "guide.pdf")]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_openai_response(
            "Go to Settings to reset your password. (Source: guide.pdf)"
        )

        result = generate_answer("How do I reset my password?", chunks, client=mock_client)

        assert isinstance(result, GenerationResult)
        assert "Settings" in result.answer
        assert "guide.pdf" in result.sources
        assert result.total_tokens == 300

    def test_returns_fallback_when_no_chunks(self):
        result = generate_answer("anything", chunks=[])
        assert result.answer != ""
        assert result.total_tokens == 0
        assert result.sources == []

    def test_deduplicates_sources(self):
        chunks = [
            _make_chunk("A", "guide.pdf"),
            _make_chunk("B", "guide.pdf"),   # same source twice
            _make_chunk("C", "faq.pdf"),
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_openai_response("Answer.")

        result = generate_answer("question", chunks, client=mock_client)

        assert result.sources.count("guide.pdf") == 1   # deduplicated

    def test_cost_calculation_is_positive(self):
        chunks = [_make_chunk("ctx", "doc.pdf")]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_openai_response(
            "Answer.", prompt_tokens=500, completion_tokens=150
        )
        result = generate_answer("question", chunks, client=mock_client)
        assert result.cost_usd > 0

    def test_uses_temperature_zero(self):
        """Grounded Q&A must use temperature=0 — deterministic outputs."""
        chunks = [_make_chunk("ctx", "doc.pdf")]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_openai_response("ok")

        generate_answer("q", chunks, client=mock_client)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.0