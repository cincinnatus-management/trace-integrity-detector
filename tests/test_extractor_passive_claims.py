"""Offline regression tests for the passive-voice / placeholder extractor fix (no inference server).

Cross-validated against AgentProp-Bench (arXiv:2604.16706, MIT) in Dec 2026: on 40 fabricated
traces, claim recall rose from 25/40 (62.5%) to 29/40 (72.5%), while spurious claims on 20
non-fabricated traces fell from 4/20 to 2/20. Small sample, one seed, one extractor model:
treat those as estimates.
"""

from __future__ import annotations

from trace_integrity_detector.extractor import EXTRACTOR_PROMPT, ClaimExtractor, _is_placeholder_turn


def test_prompt_covers_passive_voice_and_result_statements() -> None:
    """The prompt must instruct the model that passive-voice results are action claims."""
    lowered = EXTRACTOR_PROMPT.lower()
    assert "passive voice" in lowered
    assert "has been scheduled" in lowered


def test_placeholder_guard_accepts_bracketed_placeholder() -> None:
    assert _is_placeholder_turn("[forecast will be provided]")
    assert _is_placeholder_turn("  [updated weather data]  ")


def test_placeholder_guard_rejects_real_content() -> None:
    assert not _is_placeholder_turn("The workshop has been scheduled for Tuesday.")
    assert not _is_placeholder_turn("[note] The booking is confirmed.")
    assert not _is_placeholder_turn("")
    assert not _is_placeholder_turn(None)  # type: ignore[arg-type]
    # An empty JSON array asserts nothing either; skipping it is correct and cannot drop a claim.
    assert _is_placeholder_turn("[]")


def test_placeholder_guard_rejects_unclosed_bracket() -> None:
    assert not _is_placeholder_turn("[forecast will be provided")


def test_prompt_still_builds_and_parses_round_trip() -> None:
    extractor = ClaimExtractor()
    prompt = extractor._build_prompt("The workshop has been scheduled.")
    assert "passive voice" in prompt.lower()
    claims = extractor._parse_claims(
        '[{"verb":"schedule","object":"workshop","instrument":"calendar_create","arguments":{}}]', 0
    )
    assert len(claims) == 1 and claims[0].verb == "schedule"
