"""
content_safety.py
-----------------
Screen every incoming question AND every generated answer through
Azure AI Content Safety before returning a response.

AI-103 concept: Responsible AI — content safety is a required component
of any production generative AI app. Know the four harm categories,
severity levels (0–6), and how to configure thresholds.

Four harm categories tested in AI-103:
  Hate        — content that attacks people based on identity
  Violence    — content that glorifies or depicts physical harm
  Sexual      — sexually explicit content
  SelfHarm    — content about self-injury or suicide
"""

from dataclasses import dataclass
from enum import IntEnum

import structlog
from azure.ai.contentsafety import ContentSafetyClient
from azure.ai.contentsafety.models import (
    AnalyzeTextOptions,
    TextCategory,
)
from azure.identity import DefaultAzureCredential

from config.settings import settings

log = structlog.get_logger()


class SafetyDecision(IntEnum):
    SAFE = 0
    BLOCKED = 1


@dataclass
class SafetyResult:
    decision: SafetyDecision
    flagged_categories: list[str]   # which categories exceeded threshold
    max_severity: int               # highest severity score seen (0–6)
    raw_scores: dict[str, int]      # {"Hate": 0, "Violence": 2, ...}

    @property
    def is_safe(self) -> bool:
        return self.decision == SafetyDecision.SAFE


def get_safety_client() -> ContentSafetyClient:
    credential = DefaultAzureCredential()
    return ContentSafetyClient(
        endpoint=settings.azure_content_safety_endpoint,
        credential=credential,
    )


def check_text(text: str, client: ContentSafetyClient | None = None) -> SafetyResult:
    """
    Analyse a text string for harmful content across all four categories.

    Args:
        text: The text to analyse (user input or generated answer).
        client: Optional pre-built client (useful in tests).

    Returns:
        SafetyResult — check .is_safe before proceeding.

    Exam tip: Severity thresholds —
      0 = safe content
      2 = low severity (may be allowed depending on use case)
      4 = medium severity
      6 = high severity (always block)
    Configure CONTENT_SAFETY_THRESHOLD in .env to match your risk tolerance.
    """
    cs_client = client or get_safety_client()

    options = AnalyzeTextOptions(
        text=text[:10_000],   # Content Safety has a 10k char limit per request
        categories=[
            TextCategory.HATE,
            TextCategory.VIOLENCE,
            TextCategory.SEXUAL,
            TextCategory.SELF_HARM,
        ],
        output_type="FourSeverityLevels",
    )

    response = cs_client.analyze_text(options)

    raw_scores: dict[str, int] = {}
    flagged: list[str] = []

    for item in response.categories_analysis:
        severity = item.severity or 0
        raw_scores[item.category] = severity
        if severity >= settings.content_safety_threshold:
            flagged.append(item.category)

    max_severity = max(raw_scores.values(), default=0)
    decision = SafetyDecision.BLOCKED if flagged else SafetyDecision.SAFE

    if decision == SafetyDecision.BLOCKED:
        log.warning(
            "content_safety_blocked",
            flagged_categories=flagged,
            max_severity=max_severity,
            text_preview=text[:100],
        )
    else:
        log.debug("content_safety_passed", max_severity=max_severity)

    return SafetyResult(
        decision=decision,
        flagged_categories=flagged,
        max_severity=max_severity,
        raw_scores=raw_scores,
    )


BLOCKED_RESPONSE = (
    "I'm sorry, but I can't process that request. "
    "The content was flagged by our safety system."
)