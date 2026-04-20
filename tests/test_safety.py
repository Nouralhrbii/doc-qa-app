"""
test_safety.py
--------------
Unit tests for the content safety layer.
Mocks Azure AI Content Safety so no real API calls are made.

AI-103 exam tip: Know the four harm categories and severity scale (0–6).
These tests document exactly how the safety check behaves at each threshold.

Run with:
  pytest tests/test_safety.py -v
"""

from unittest.mock import MagicMock, patch

import pytest

from src.safety.content_safety import SafetyDecision, SafetyResult, check_text


def _make_category(name: str, severity: int):
    """Build a mock category analysis item."""
    item = MagicMock()
    item.category = name
    item.severity = severity
    return item


def _make_safety_response(scores: dict[str, int]):
    """
    Build a mock Content Safety API response.

    Args:
        scores: {"Hate": 0, "Violence": 2, "Sexual": 0, "SelfHarm": 0}
    """
    mock = MagicMock()
    mock.categories_analysis = [_make_category(k, v) for k, v in scores.items()]
    return mock


@patch("src.safety.content_safety.get_safety_client")
def test_safe_input_passes(mock_get_client):
    """All-zero severity scores should pass with SAFE decision."""
    mock_client = MagicMock()
    mock_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 0, "Violence": 0, "Sexual": 0, "SelfHarm": 0}
    )
    mock_get_client.return_value = mock_client

    result = check_text("How do I reset my password?")

    assert result.is_safe is True
    assert result.decision == SafetyDecision.SAFE
    assert result.flagged_categories == []
    assert result.max_severity == 0


@patch("src.safety.content_safety.get_safety_client")
def test_high_severity_hate_is_blocked(mock_get_client):
    """Severity 6 on Hate should block the request."""
    mock_client = MagicMock()
    mock_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 6, "Violence": 0, "Sexual": 0, "SelfHarm": 0}
    )
    mock_get_client.return_value = mock_client

    result = check_text("some hateful content")

    assert result.is_safe is False
    assert result.decision == SafetyDecision.BLOCKED
    assert "Hate" in result.flagged_categories
    assert result.max_severity == 6


@patch("src.safety.content_safety.get_safety_client")
def test_multiple_categories_flagged(mock_get_client):
    """Multiple categories above threshold should all appear in flagged_categories."""
    mock_client = MagicMock()
    mock_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 4, "Violence": 4, "Sexual": 0, "SelfHarm": 2}
    )
    mock_get_client.return_value = mock_client

    # Default threshold = 2, so all categories >= 2 get flagged
    result = check_text("problematic content")

    assert result.is_safe is False
    assert set(result.flagged_categories) == {"Hate", "Violence", "SelfHarm"}


@patch("src.safety.content_safety.get_safety_client")
def test_raw_scores_are_returned(mock_get_client):
    """raw_scores dict should contain all four categories with exact severity values."""
    mock_client = MagicMock()
    mock_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 0, "Violence": 2, "Sexual": 0, "SelfHarm": 0}
    )
    mock_get_client.return_value = mock_client

    result = check_text("neutral text")

    assert result.raw_scores["Violence"] == 2
    assert result.raw_scores["Hate"] == 0


@patch("src.safety.content_safety.get_safety_client")
def test_text_truncated_to_10k_chars(mock_get_client):
    """Inputs longer than 10,000 chars should be truncated before the API call."""
    mock_client = MagicMock()
    mock_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 0, "Violence": 0, "Sexual": 0, "SelfHarm": 0}
    )
    mock_get_client.return_value = mock_client

    long_text = "a" * 20_000
    check_text(long_text)

    call_args = mock_client.analyze_text.call_args[0][0]
    assert len(call_args.text) == 10_000


@patch("src.safety.content_safety.get_safety_client")
def test_safety_result_passed_to_client(mock_get_client):
    """When a client is passed explicitly, get_safety_client() should NOT be called."""
    explicit_client = MagicMock()
    explicit_client.analyze_text.return_value = _make_safety_response(
        {"Hate": 0, "Violence": 0, "Sexual": 0, "SelfHarm": 0}
    )

    check_text("test", client=explicit_client)

    mock_get_client.assert_not_called()
    explicit_client.analyze_text.assert_called_once()