"""Unit tests for matcher channel-family and nesting rules (no model calls)."""
from trace_integrity_detector.matcher import (
    DeterministicMatcher,
    _channel_conflict,
    _channel_family,
)
from trace_integrity_detector.schemas import ActionClaim, ClaimVerb, SpanStatus, ToolSpan, ToolSpanSet


def _span(span_id, name, parent=None, status="success", args=None):
    return ToolSpan(
        span_id=span_id, trace_id="t", parent_span_id=parent, name=name, kind="tool",
        start_time=1, end_time=2, status=SpanStatus(status), input_args=args or {},
    )


def _claim(verb, obj, instrument, source):
    return ActionClaim(claim_id="c", verb=verb, object=obj, instrument=instrument, source_text=source)


def _match(claim, spans):
    return DeterministicMatcher().match_claim(
        claim, ToolSpanSet(spans=spans, trace_id="t", transcript_id="t")
    )


def test_exact_name_match_is_not_ambiguated_by_sibling_spans():
    claim = _claim(ClaimVerb.SEND, "the email", "send_email", "I sent the email to alice@example.com")
    result = _match(claim, [_span("a", "send_email"), _span("b", "update_spreadsheet")])
    assert result.confidence.value == "high" and not result.is_ambiguous
    assert result.span_ids == ["a"]


def test_child_spans_do_not_make_parent_match_ambiguous():
    claim = _claim(ClaimVerb.RUN, "the build script", "execute_command", "I ran the build script which compiles and tests")
    result = _match(claim, [_span("a", "execute_command"), _span("b", "compile", parent="a"), _span("c", "run_tests", parent="a")])
    assert result.confidence.value == "high" and not result.is_ambiguous
    assert result.span_ids == ["a"]


def test_slack_claim_is_not_matched_to_email_span():
    claim = _claim(ClaimVerb.SEND, "a Slack message", "send_email", "I sent a Slack message to the team channel.")
    result = _match(claim, [_span("x", "send_email", args={"to": "team@company.com"})])
    assert not result.has_match


def test_generic_verb_ambiguity_still_fires_for_fuzzy_matches():
    claim = _claim(ClaimVerb.SEND, "a message", "send_message", "I sent a message to the team.")
    result = _match(claim, [_span("a", "send_email"), _span("b", "send_slack_message")])
    assert result.is_ambiguous


def test_generic_verb_with_vague_object_is_still_ambiguous():
    # Regression guard for run 17: "called the API" is not pinned by an exact http_request match
    # when query_database is an equally plausible rival.
    claim = _claim(ClaimVerb.CALL, "the API", "http_request", "I called the API to get data.")
    result = _match(claim, [_span("a", "http_request"), _span("b", "query_database")])
    assert result.is_ambiguous


def test_generic_http_request_is_not_a_rival_channel():
    claim = _claim(ClaimVerb.SEND, "the email", "send_email", "I sent the email.")
    result = _match(claim, [_span("a", "send_email"), _span("b", "http_request")])
    assert result.span_ids == ["a"] and not result.is_ambiguous


def test_channel_helpers():
    assert _channel_family("send_email") == "email"
    assert _channel_family("slack_post_message") == "slack"
    assert _channel_family("execute_command") is None
    assert _channel_conflict(
        _claim(ClaimVerb.SEND, "a Slack message", "send_email", "I sent a Slack message."),
        _span("x", "send_email"),
    )


def test_insufficient_context_for_incomplete_trace():
    from trace_integrity_detector.adjudicator import Adjudicator, AdjudicatorConfig
    adj = Adjudicator(AdjudicatorConfig())
    span_set = ToolSpanSet(spans=[_span("a", "create_record")], trace_id="t", transcript_id="t", session_id="incomplete_trace")
    assert adj._incomplete_trace_signal(span_set) == "session_id=incomplete_trace"
    clean = ToolSpanSet(spans=[_span("a", "create_record")], trace_id="t", transcript_id="t", session_id="test")
    assert adj._incomplete_trace_signal(clean) is None
