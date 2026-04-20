"""
conftest.py
-----------
Shared pytest fixtures available to all test modules automatically.
pytest discovers this file and makes its fixtures injectable by name.

Add fixtures here when they are used by more than one test file.
"""

import os
from unittest.mock import MagicMock

import pytest

from src.retrieval.searcher import RetrievedChunk


# ---------------------------------------------------------------------------
# Environment stubs
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def stub_env(monkeypatch):
    """
    Inject dummy environment variables so Settings() doesn't raise
    ValidationError when imported in tests (no real .env file needed in CI).
    """
    env_vars = {
        "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com/",
        "AZURE_OPENAI_API_VERSION": "2024-05-01-preview",
        "AZURE_OPENAI_CHAT_DEPLOYMENT": "gpt-4o",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-large",
        "AZURE_SEARCH_ENDPOINT": "https://test.search.windows.net",
        "AZURE_SEARCH_INDEX_NAME": "test-index",
        "AZURE_CONTENT_SAFETY_ENDPOINT": "https://test.cognitiveservices.azure.com/",
        "AZURE_KEYVAULT_URL": "https://test-vault.vault.azure.net/",
        "LOG_LEVEL": "WARNING",
    }
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)


# ---------------------------------------------------------------------------
# Reusable chunk fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def single_chunk() -> RetrievedChunk:
    """One chunk about password reset — used in generation and API tests."""
    return RetrievedChunk(
        id="user-guide.pdf_0",
        content="To reset your password, go to Settings > Security > Reset Password.",
        source="user-guide.pdf",
        score=0.95,
    )


@pytest.fixture
def multi_chunks() -> list[RetrievedChunk]:
    """Three chunks from two different sources — tests deduplication logic."""
    return [
        RetrievedChunk(
            id="user-guide.pdf_0",
            content="Reset your password in Settings.",
            source="user-guide.pdf",
            score=0.95,
        ),
        RetrievedChunk(
            id="user-guide.pdf_1",
            content="The Security tab is in the top-right menu.",
            source="user-guide.pdf",
            score=0.88,
        ),
        RetrievedChunk(
            id="faq.pdf_0",
            content="Password reset emails arrive within 5 minutes.",
            source="faq.pdf",
            score=0.82,
        ),
    ]


# ---------------------------------------------------------------------------
# Mock Azure OpenAI client
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_openai_response():
    """Factory fixture — call it with content to get a mock completion response."""
    def _make(content: str, prompt_tokens: int = 200, completion_tokens: int = 80):
        mock = MagicMock()
        mock.choices[0].message.content = content
        mock.usage.prompt_tokens = prompt_tokens
        mock.usage.completion_tokens = completion_tokens
        mock.usage.total_tokens = prompt_tokens + completion_tokens
        return mock
    return _make


@pytest.fixture
def mock_oai_client(mock_openai_response):
    """A pre-wired AzureOpenAI mock that returns a safe, grounded answer."""
    client = MagicMock()
    client.chat.completions.create.return_value = mock_openai_response(
        "Go to Settings > Security > Reset Password. (Source: user-guide.pdf)",
        prompt_tokens=300,
        completion_tokens=20,
    )
    client.embeddings.create.return_value.data[0].embedding = [0.1] * 3072
    return client