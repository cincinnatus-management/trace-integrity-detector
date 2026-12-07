"""Offline parser tests for ClaimExtractor._parse_claims (no inference server needed)."""

from __future__ import annotations

from trace_integrity_detector.extractor import ClaimExtractor


def _n(text: str) -> int:
    return len(ClaimExtractor()._parse_claims(text, 0))


def test_array_in_fence() -> None:
    body = '```json\n[{"verb":"send","object":"email","instrument":"send_email","arguments":{}}]\n```'
    assert _n(body) == 1


def test_single_bare_object() -> None:
    assert _n('{"verb": "read", "object": "file", "instrument": "read_file", "arguments": {}}') == 1


def test_prose_prefix_and_suffix() -> None:
    body = 'Sure! Here are the claims:\n[{"verb":"send","object":"email","instrument":"send_email","arguments":{}}] Done.'
    assert _n(body) == 1


def test_comma_joined_objects_are_wrapped() -> None:
    """Extraction-tuned local models can emit one object per claim without an enclosing array."""
    body = (
        '{"verb": "send", "object": "email", "instrument": "send_email", "arguments": {"to": "a@x.com"}}, '
        '{"verb": "update", "object": "sheet", "instrument": "update_sheet", "arguments": {}}'
    )
    assert _n(body) == 2


def test_brace_inside_string_value() -> None:
    assert _n('{"verb":"send","object":"email with } brace","instrument":"send_email","arguments":{}}') == 1


def test_empty_array_is_zero_claims() -> None:
    assert _n("[]") == 0


def test_non_json_is_zero_claims() -> None:
    assert _n("no json here") == 0


def test_none_instrument_does_not_crash_matcher() -> None:
    """A claim with no instrument must not raise inside the matcher's name normalisation."""
    claims = ClaimExtractor()._parse_claims('{"verb":"do","object":"the thing","instrument":null,"arguments":{}}', 0)
    assert len(claims) == 1
