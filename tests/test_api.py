"""
test_api.py
-----------
Integration tests for the FastAPI application.
Uses FastAPI's TestClient — no real HTTP server needed.
All Azure calls are mocked via dependency injection overrides.

Run with:
  pytest tests/test_api.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.retrieval.searcher import RetrievedChunk
from src.safety.content_safety import SafetyDecision, SafetyResult

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_result() -> SafetyResult:
    return SafetyResult(
        decision=SafetyDecision.SAFE,
        flagged_categories=[],
        max_severity=0,
        raw_scores={"Hate": 0, "Violence": 0, "Sexual": 0, "SelfHarm": 0},
    )


def _blocked_result(category: str = "Hate") -> SafetyResult:
    return SafetyResult(
        decision=SafetyDecision.BLOCKED,
        flagged_categories=[category],
        max_severity=6,
        raw_scores={"Hate": 6, "Violence": 0, "Sexual": 0, "SelfHarm": 0},
    )


def _chunk(content: str = "Reset password in Settings.", source: str = "guide.pdf") -> RetrievedChunk:
    return RetrievedChunk(id="guide_0", content=content, source=source, score=0.95)


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_returns_ok_status(self):
        response = client.get("/health")
        assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Ask endpoint — happy path
# ---------------------------------------------------------------------------

class TestAskEndpointHappyPath:
    @patch("api.main.check_text", return_value=_safe_result())
    @patch("api.main.search", return_value=[_chunk()])
    @patch("api.main.generate_answer")
    def test_returns_200_with_answer(self, mock_gen, mock_search, mock_safety):
        from src.generation.generator import GenerationResult
        mock_gen.return_value = GenerationResult(
            answer="Go to Settings. (Source: guide.pdf)",
            sources=["guide.pdf"],
            prompt_tokens=200,
            completion_tokens=30,
            total_tokens=230,
        )

        response = client.post("/ask", json={"question": "How do I reset my password?"})

        assert response.status_code == 200
        body = response.json()
        assert "answer" in body
        assert "sources" in body
        assert "guide.pdf" in body["sources"]
        assert "latency_ms" in body
        assert body["total_tokens"] == 230

    @patch("api.main.check_text", return_value=_safe_result())
    @patch("api.main.search", return_value=[_chunk()])
    @patch("api.main.generate_answer")
    def test_latency_ms_is_positive(self, mock_gen, mock_search, mock_safety):
        from src.generation.generator import GenerationResult
        mock_gen.return_value = GenerationResult(
            answer="Answer.", sources=["guide.pdf"],
            prompt_tokens=100, completion_tokens=10, total_tokens=110,
        )
        response = client.post("/ask", json={"question": "Question?"})
        assert response.json()["latency_ms"] >= 0


# ---------------------------------------------------------------------------
# Ask endpoint — safety blocks
# ---------------------------------------------------------------------------

class TestAskEndpointSafetyBlocks:
    @patch("api.main.check_text", return_value=_blocked_result("Hate"))
    def test_blocked_input_returns_400(self, mock_safety):
        response = client.post("/ask", json={"question": "harmful content"})
        assert response.status_code == 400

    @patch("api.main.check_text", return_value=_blocked_result())
    def test_blocked_input_body_contains_error(self, mock_safety):
        response = client.post("/ask", json={"question": "harmful"})
        body = response.json()
        assert "content_safety_violation" in body["detail"]["error"]
        assert "Hate" in body["detail"]["flagged_categories"]

    @patch("api.main.check_text")
    @patch("api.main.search", return_value=[_chunk()])
    @patch("api.main.generate_answer")
    def test_blocked_output_returns_500(self, mock_gen, mock_search, mock_safety):
        from src.generation.generator import GenerationResult
        mock_safety.side_effect = [_safe_result(), _blocked_result("Violence")]
        mock_gen.return_value = GenerationResult(
            answer="Bad output.", sources=["guide.pdf"],
            prompt_tokens=100, completion_tokens=10, total_tokens=110,
        )
        response = client.post("/ask", json={"question": "question"})
        assert response.status_code == 500


# ---------------------------------------------------------------------------
# Ask endpoint — empty retrieval
# ---------------------------------------------------------------------------

class TestAskEndpointNoResults:
    @patch("api.main.check_text", return_value=_safe_result())
    @patch("api.main.search", return_value=[])
    def test_empty_search_returns_200_with_fallback(self, mock_search, mock_safety):
        response = client.post("/ask", json={"question": "question with no matches"})
        assert response.status_code == 200
        body = response.json()
        assert body["sources"] == []
        assert body["answer"] != ""


# ---------------------------------------------------------------------------
# Ask endpoint — request validation
# ---------------------------------------------------------------------------

class TestAskEndpointValidation:
    def test_missing_question_returns_422(self):
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_question_too_short_returns_422(self):
        response = client.post("/ask", json={"question": "Hi"})
        assert response.status_code == 422

    def test_top_k_out_of_range_returns_422(self):
        response = client.post("/ask", json={"question": "Valid question here?", "top_k": 99})
        assert response.status_code == 422

    def test_top_k_defaults_to_5(self):
        """Verify the default is passed through without needing to specify it."""
        from api.models import AskRequest
        req = AskRequest(question="How do I reset my password?")
        assert req.top_k == 5