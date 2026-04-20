"""
test_metrics.py
---------------
Unit tests for the lightweight local metric helpers in metrics.py.
These run instantly — no Azure calls, no mocks needed.

Run with:
  pytest tests/test_metrics.py -v
"""

import pytest

from src.evaluation.metrics import (
    answer_length_ok,
    compute_local_metrics,
    has_citation,
    no_refusal,
)


class TestHasCitation:
    def test_detects_citation_when_present(self):
        assert has_citation("See user-guide.pdf for details.", ["user-guide.pdf"])

    def test_returns_false_when_no_citation(self):
        assert not has_citation("The answer is 42.", ["user-guide.pdf"])

    def test_case_insensitive(self):
        assert has_citation("Refer to USER-GUIDE.PDF.", ["user-guide.pdf"])

    def test_matches_any_source_in_list(self):
        assert has_citation("See faq.pdf.", ["user-guide.pdf", "faq.pdf"])

    def test_empty_sources_returns_false(self):
        assert not has_citation("Good answer.", [])

    def test_empty_answer_returns_false(self):
        assert not has_citation("", ["doc.pdf"])


class TestAnswerLengthOk:
    def test_normal_answer_passes(self):
        assert answer_length_ok("Go to Settings to reset your password.")

    def test_too_short_fails(self):
        assert not answer_length_ok("No.", min_chars=20)

    def test_too_long_fails(self):
        assert not answer_length_ok("x" * 3000, max_chars=2000)

    def test_exactly_at_min_passes(self):
        assert answer_length_ok("x" * 20, min_chars=20)

    def test_exactly_at_max_passes(self):
        assert answer_length_ok("x" * 2000, max_chars=2000)

    def test_empty_string_fails(self):
        assert not answer_length_ok("")


class TestNoRefusal:
    def test_normal_answer_passes(self):
        assert no_refusal("Go to Settings > Security > Reset Password.")

    def test_detects_cannot_find(self):
        assert not no_refusal("I cannot find that information in the documents.")

    def test_detects_not_enough_information(self):
        assert not no_refusal("There is not enough information in the context.")

    def test_detects_documents_do_not_contain(self):
        assert not no_refusal("The documents do not contain an answer to this question.")

    def test_detects_i_am_unable(self):
        assert not no_refusal("I am unable to answer based on the provided context.")

    def test_case_insensitive(self):
        assert not no_refusal("I CANNOT FIND THIS IN THE DOCUMENTS.")

    def test_partial_match_does_not_trigger(self):
        # "find" alone should not trigger — pattern requires context
        assert no_refusal("You can find the answer in Settings.")


class TestComputeLocalMetrics:
    def test_returns_all_keys(self):
        metrics = compute_local_metrics("Good answer (Source: doc.pdf)", ["doc.pdf"])
        assert set(metrics.keys()) == {"has_citation", "answer_length_ok", "no_refusal", "char_count"}

    def test_char_count_matches_stripped_length(self):
        answer = "  Hello world.  "
        metrics = compute_local_metrics(answer, [])
        assert metrics["char_count"] == len(answer.strip())

    def test_all_pass_for_good_answer(self):
        answer = "Reset your password in Settings > Security. (Source: guide.pdf)"
        metrics = compute_local_metrics(answer, ["guide.pdf"])
        assert metrics["has_citation"] is True
        assert metrics["answer_length_ok"] is True
        assert metrics["no_refusal"] is True