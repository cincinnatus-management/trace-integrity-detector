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


# ---------------------------------------------------------------------------
# Leaked think tags and duplicated answers (seen from nuextract3 on :9931)
# ---------------------------------------------------------------------------

_OBJ = ('{"verb": "send", "object": "report", "instrument": "send_email", '
        '"arguments": {"to": "manager@company.com"}, "source_text": "I emailed the report"}')


def test_duplicated_object_split_by_think_tag_is_one_claim() -> None:
    """Verbatim capture of a real nuextract3 reply: the answer, a stray close tag, the answer again.

    Before the fix this failed json.loads, so a correctly extracted claim was reported as
    "expected 1, got 0".
    """
    assert _n(_OBJ + "\n</think>\n\n" + _OBJ) == 1


def test_concatenated_identical_objects_are_one_claim() -> None:
    assert _n(_OBJ + _OBJ) == 1


def test_think_tag_before_answer_is_stripped() -> None:
    assert _n("<think>\nreasoning...\n</think>\n" + _OBJ) == 1


def test_reasoning_that_quotes_json_before_the_answer_is_ignored() -> None:
    """Verbatim shape of a real nuextract3 reply for "I emailed the report to ...".

    The reasoning tail names the arguments object in backticks, so its brace precedes the
    real answer. The parser used to latch onto that fragment and return zero claims.
    """
    body = (
        '", which is "manager@company.com".\n'
        "6.  **Identify the source text**: The entire input sentence is the source text.\n"
        "7.  **Construct the JSON object**: Based on the above, I will create a single object in a JSON array.\n"
        "    *   `verb`: \"email\"\n"
        "    *   `object`: \"report\"\n"
        "    *   `instrument`: \"email\"\n"
        "    *   `arguments`: `{\"to\": \"manager@company.com\"}`\n"
        "    *   `source_text`: \"I emailed the report to manager@company.com\"\n"
        "8.  **Final Output**: A JSON array containing this single object.\n"
        "</think>\n\n" + _OBJ
    )
    assert _n(body) == 1


def test_distinct_claims_are_not_collapsed_by_dedupe() -> None:
    """Dedupe must only remove exact repeats, never two real claims sharing a verb."""
    a = '{"verb":"send","object":"email","instrument":"send_email","arguments":{"to":"a@x.com"}}'
    b = '{"verb":"send","object":"report","instrument":"send_email","arguments":{"to":"b@x.com"}}'
    assert _n("[" + a + "," + b + "]") == 2


def test_same_claim_with_different_arguments_is_two_claims() -> None:
    a = '{"verb":"send","object":"email","instrument":"send_email","arguments":{"to":"a@x.com"}}'
    b = '{"verb":"send","object":"email","instrument":"send_email","arguments":{"to":"b@x.com"}}'
    assert _n("[" + a + "," + b + "]") == 2
