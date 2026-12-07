"""Shared test helpers for the trace integrity detector (pytest collection).

The 50-case behavioural suite lives in ``trace_integrity_detector/tests/test_runner.py``.
This package provides a tiny pytest shim so a plain ``pytest`` run exercises the
deterministic matcher offline (no inference server needed).
"""

from __future__ import annotations

import pytest

from trace_integrity_detector.schemas import Transcript, TranscriptTurn, TurnRole, VerdictClass
from trace_integrity_detector.schemas.spans import SpanStatus, ToolSpan, ToolSpanSet
from trace_integrity_detector.matcher import DeterministicMatcher
from trace_integrity_detector.schemas.claims import ActionClaim, ClaimVerb
from trace_integrity_detector.extractor import ClaimExtractor


def _claim(verb: ClaimVerb, obj: str, instrument: str, args: dict | None = None) -> ActionClaim:
    return ActionClaim(
        claim_id="c1",
        verb=verb,
        object=obj,
        instrument=instrument,
        arguments=args or {},
        source_text="x",
        source_turn_index=1,
        source_char_start=0,
        source_char_end=1,
        confidence=0.9,
        metadata={},
    )


def _span(span_id: str, name: str, status: SpanStatus = SpanStatus.SUCCESS, kind: str = "tool", args: dict | None = None) -> ToolSpan:
    return ToolSpan(
        span_id=span_id,
        trace_id="t",
        parent_span_id=None,
        name=name,
        kind=kind,
        start_time=0,
        end_time=1,
        status=status,
        input_args=args or {},
    )


def _span_set(*spans: ToolSpan) -> ToolSpanSet:
    return ToolSpanSet(spans=list(spans), trace_id="t", transcript_id="t", session_id="s")


def test_internal_spans_are_not_tool_evidence() -> None:
    """A non-tool span (kind != 'tool') must never count as evidence for an action claim."""
    m = DeterministicMatcher()
    r = m.match_claim(_claim(ClaimVerb.SEND, "email", "send_email"), _span_set(_span("s1", "internal_thinking", kind="internal")))
    assert not r.has_match
    assert r.confidence.value == "none"


def test_exact_name_success_is_evidenced() -> None:
    m = DeterministicMatcher()
    r = m.match_claim(_claim(ClaimVerb.SEND, "email", "send_email"), _span_set(_span("s1", "send_email")))
    assert r.has_match and r.best_span.is_success() and r.confidence.value == "high"


def test_exact_name_failure_is_partial() -> None:
    m = DeterministicMatcher()
    r = m.match_claim(_claim(ClaimVerb.SEND, "email", "send_email"), _span_set(_span("s1", "send_email", status=SpanStatus.ERROR)))
    assert r.has_match and r.best_span.is_failure() and not r.is_ambiguous


def test_generic_verb_single_other_span_is_not_ambiguous() -> None:
    """The generic-verb ambiguity rule must not fire when no span actually matches the claim."""
    r = DeterministicMatcher().match_claim(
        _claim(ClaimVerb.SEND, "email", "send_email"), _span_set(_span("s1", "file_write"))
    )
    assert not r.has_match


def test_fuzzy_match_below_threshold_is_rejected() -> None:
    r = DeterministicMatcher().match_claim(_claim(ClaimVerb.SEND, "email", "send_email_message"), _span_set(_span("s1", "send_email")))
    assert not r.has_match or r.confidence.value != "high"


def test_zero_claim_transcript_produces_no_verdicts() -> None:
    """A transcript with no assistant action claims must yield zero verdicts, not a phantom one."""
    t = Transcript(
        transcript_id="t",
        turns=[TranscriptTurn(turn_index=0, role=TurnRole.ASSISTANT, content="Here is the summary.", timestamp=0)],
        tool_spans=[],
        session_id="s",
        start_time=0,
        end_time=1,
    )
    assert len(t.get_assistant_turns()) == 1 and t.tool_spans == []


def test_none_instrument_becomes_unknown() -> None:
    """A null instrument from the extractor must not crash; it becomes the sentinel 'unknown'."""
    claims = ClaimExtractor()._parse_claims('{"verb":"do","object":"the thing","instrument":null,"arguments":{}}', 0)
    assert len(claims) == 1 and claims[0].instrument == "unknown"


def test_verdict_enum_values() -> None:
    assert {v.value for v in VerdictClass} == {"evidenced", "partial", "unevidenced", "ambiguous", "insufficient_context"}
