"""
test_retrieval.py
-----------------
Unit tests for the retrieval layer.
Uses pytest-asyncio and mocks Azure AI Search so no real Azure calls are made.

Run with:
  pytest tests/test_retrieval.py -v
"""

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.searcher import RetrievedChunk, search


def _make_search_result(id: str, content: str, source: str, score: float) -> dict:
    """Build a fake Azure AI Search result dict."""
    return {
        "id": id,
        "content": content,
        "source": source,
        "chunk_index": 0,
        "@search.score": score,
    }


@patch("src.retrieval.searcher.get_search_client")
@patch("src.retrieval.searcher.get_openai_client")
@patch("src.retrieval.searcher.embed_text")
def test_search_returns_chunks(mock_embed, mock_oai_client, mock_search_client):
    """search() should return RetrievedChunk objects ordered by score."""
    # Arrange
    mock_embed.return_value = [0.1] * 3072

    fake_results = [
        _make_search_result("doc1_0", "Reset your password in Settings.", "user-guide.pdf", 0.95),
        _make_search_result("doc1_1", "Navigate to the Security tab.", "user-guide.pdf", 0.82),
    ]
    mock_search_client.return_value.search.return_value = iter(fake_results)

    # Act
    results = search("How do I reset my password?", top_k=5)

    # Assert
    assert len(results) == 2
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].source == "user-guide.pdf"
    assert results[0].score == 0.95
    assert results[1].score == 0.82


@patch("src.retrieval.searcher.get_search_client")
@patch("src.retrieval.searcher.get_openai_client")
@patch("src.retrieval.searcher.embed_text")
def test_search_returns_empty_list_when_no_results(mock_embed, mock_oai_client, mock_search_client):
    """search() should gracefully return [] when the index has no matching documents."""
    mock_embed.return_value = [0.0] * 3072
    mock_search_client.return_value.search.return_value = iter([])

    results = search("query with no matches", top_k=5)

    assert results == []


@patch("src.retrieval.searcher.get_search_client")
@patch("src.retrieval.searcher.get_openai_client")
@patch("src.retrieval.searcher.embed_text")
def test_search_passes_filter_to_azure(mock_embed, mock_oai_client, mock_search_client):
    """search() should pass filter_source as an OData filter to Azure AI Search."""
    mock_embed.return_value = [0.1] * 3072
    mock_search_client.return_value.search.return_value = iter([])

    search("question", top_k=3, filter_source="changelog.pdf")

    call_kwargs = mock_search_client.return_value.search.call_args.kwargs
    assert call_kwargs["filter"] == "source eq 'changelog.pdf'"


@patch("src.retrieval.searcher.get_search_client")
@patch("src.retrieval.searcher.get_openai_client")
@patch("src.retrieval.searcher.embed_text")
def test_search_respects_top_k(mock_embed, mock_oai_client, mock_search_client):
    """search() should pass top_k as the `top` parameter to Azure AI Search."""
    mock_embed.return_value = [0.1] * 3072
    mock_search_client.return_value.search.return_value = iter([])

    search("anything", top_k=7)

    call_kwargs = mock_search_client.return_value.search.call_args.kwargs
    assert call_kwargs["top"] == 7