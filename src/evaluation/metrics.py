"""
metrics.py
----------
Lightweight metric helpers that do NOT require Azure AI Evaluation.
Use these for fast local sanity checks before running the full
cloud evaluation in evaluator.py.

Three self-contained checks:
  1. has_citation      — does the answer reference a source document?
  2. answer_length_ok  — is the answer within a sensible length range?
  3. no_refusal        — did the model actually attempt to answer?

AI-103 exam tip: Know the difference between these lightweight checks
and the Azure AI Evaluation metrics (groundedness, relevance, coherence).
Lightweight checks catch obvious failures cheaply; Azure AI Evaluation
catches subtle hallucinations using a judge LLM.
"""

import re


def has_citation(answer: str, sources: list[str]) -> bool:
    """
    Check whether the answer mentions at least one source filename.

    Args:
        answer: Generated answer text.
        sources: List of source filenames used during retrieval.

    Returns:
        True if any source filename appears in the answer.

    Example:
        >>> has_citation("See user-guide.pdf for details.", ["user-guide.pdf"])
        True
        >>> has_citation("The answer is 42.", ["user-guide.pdf"])
        False
    """
    answer_lower = answer.lower()
    return any(src.lower() in answer_lower for src in sources)


def answer_length_ok(answer: str, min_chars: int = 20, max_chars: int = 2000) -> bool:
    """
    Check whether the answer is within a reasonable character range.

    Too short = likely a refusal or error.
    Too long   = model may be hallucinating beyond the context.

    Args:
        answer: Generated answer text.
        min_chars: Minimum acceptable length (default 20).
        max_chars: Maximum acceptable length (default 2000).

    Returns:
        True if len(answer) is within [min_chars, max_chars].
    """
    length = len(answer.strip())
    return min_chars <= length <= max_chars


def no_refusal(answer: str) -> bool:
    """
    Detect common refusal / fallback phrases that indicate the model
    couldn't answer from context.

    Args:
        answer: Generated answer text.

    Returns:
        False if the answer appears to be a refusal, True otherwise.

    Note: A refusal is not necessarily wrong — it's the correct response
    when the context genuinely doesn't contain the answer. Track this
    metric alongside groundedness to distinguish "correct refusal" from
    "failure to retrieve".
    """
    refusal_patterns = [
        r"i (don't|do not|cannot|can't) (find|have|know)",
        r"not (enough|sufficient) information",
        r"the (documents?|context|provided) (do(?:es)? not|don't) (contain|mention|include)",
        r"i('m| am) (unable|not able)",
        r"no information (available|found)",
        r"outside (the scope|my knowledge)",
    ]
    answer_lower = answer.lower()
    return not any(re.search(p, answer_lower) for p in refusal_patterns)


def compute_local_metrics(
    answer: str,
    sources: list[str],
) -> dict[str, bool | int]:
    """
    Run all local checks and return a summary dict.

    Args:
        answer: Generated answer text.
        sources: Source filenames used during retrieval.

    Returns:
        Dict with keys: has_citation, answer_length_ok, no_refusal, char_count.

    Usage:
        metrics = compute_local_metrics(result.answer, result.sources)
        if not metrics["has_citation"]:
            print("WARNING: answer has no source citation")
    """
    return {
        "has_citation": has_citation(answer, sources),
        "answer_length_ok": answer_length_ok(answer),
        "no_refusal": no_refusal(answer),
        "char_count": len(answer.strip()),
    }