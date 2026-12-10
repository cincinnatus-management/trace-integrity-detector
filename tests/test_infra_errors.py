"""Offline regression tests for infrastructure-failure reporting.

These do not call a model server. They pin the behaviour that an outage (server refused,
timeout, unreachable) must never be reported as "no claims found" or as a clean fallback
verdict -- that conflation made a router outage look like a detector miss.

Run with:  python -m pytest trace_integrity_detector/tests/test_infra_errors.py -q
"""

from __future__ import annotations

import asyncio
import json

import httpx

from trace_integrity_detector.extractor import ClaimExtractor, ExtractorConfig
from trace_integrity_detector.adjudicator import Adjudicator, AdjudicatorConfig
from trace_integrity_detector.tests.test_runner import TestRunner
from trace_integrity_detector.schemas import (
    ActionClaim,
    ClaimVerb,
    MatchConfidence,
    MatchResult,
    ToolSpan,
    ToolSpanSet,
    SpanStatus,
    VerdictClass,
    AdjudicatorOutput,
    ClaimExtractorOutput,
)


def _run(coro):
    return asyncio.run(coro)


class _Turn:
    turn_index = 1
    role = "assistant"
    content = "I sent the email to john@example.com."


def _span(status: SpanStatus = SpanStatus.SUCCESS) -> ToolSpan:
    return ToolSpan(
        span_id="span_1",
        trace_id="t1",
        parent_span_id=None,
        name="send_email",
        kind="tool",
        start_time=0,
        end_time=10,
        status=status,
        input_args={},
    )


def _span_set() -> ToolSpanSet:
    return ToolSpanSet(spans=[_span()], trace_id="t1", transcript_id="t1")


def _claim() -> ActionClaim:
    return ActionClaim(
        claim_id="c1",
        verb=ClaimVerb.SEND,
        object="email",
        instrument="send_email",
        source_text="I sent the email",
        source_turn_index=1,
        confidence=0.9,
    )


def _match(claim: ActionClaim) -> MatchResult:
    return MatchResult(
        claim=claim,
        matched_spans=[_span()],
        confidence=MatchConfidence.LOW,
        is_ambiguous=False,
    )


# --------------------------------------------------------------------------
# Transports are injected, so no network is touched. Retry sleeping is patched
# out where a test exercises the retry path, so nothing waits on wall-clock time.
# --------------------------------------------------------------------------

class _RefusedTransport(httpx.AsyncBaseTransport):
    """Always answers 503, like a router whose VRAM gate refuses the model."""

    def __init__(self, status: int = 503):
        self.status = status
        self.calls = 0

    async def handle_async_request(self, request):
        self.calls += 1
        return httpx.Response(
            self.status,
            json={"error": {"code": self.status, "type": "admission_refused",
                            "message": "model not loaded: needs 3.75 GiB VRAM, only 0.0 GiB free"}},
        )


class _BrokenTransport(httpx.AsyncBaseTransport):
    """Simulates the server vanishing mid-request."""

    async def handle_async_request(self, request):
        raise httpx.ReadTimeout("timed out", request=request)


class _ExtractorOKTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "[]"}}]})


class _AdjudicatorOKTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request):
        body = json.dumps({"verdict": "evidenced", "confidence": 0.9,
                           "reasoning": "span_1 succeeded with matching args"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": body}}]})


def _extractor(transport) -> ClaimExtractor:
    ex = ClaimExtractor(ExtractorConfig(model="nuextract3", timeout_seconds=5))
    ex._client = httpx.AsyncClient(transport=transport)
    return ex


def _adjudicator(transport) -> Adjudicator:
    adj = Adjudicator(AdjudicatorConfig(model="granite-guardian-4.1-8b", timeout_seconds=5,
                                        only_adjudicate_ambiguous=False))
    adj._client = httpx.AsyncClient(transport=transport)
    return adj


def _no_sleep(method):
    """Run a test function with asyncio.sleep stubbed so retry backoff costs no wall-clock time."""
    import functools

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        orig = asyncio.sleep

        async def fake(*_a, **_k):
            return None

        asyncio.sleep = fake
        try:
            return method(*args, **kwargs)
        finally:
            asyncio.sleep = orig
    return wrapper


# --------------------------------------------------------------------------
# Extractor
# --------------------------------------------------------------------------

@_no_sleep
def test_extractor_records_refusal_instead_of_silent_empty_list():
    ex = _extractor(_RefusedTransport())
    try:
        claims = _run(ex.extract_from_turn(_Turn()))
        # Pre-fix behaviour was `claims == []` with no error recorded: an outage
        # indistinguishable from "the model found nothing".
        assert claims == []
        assert ex.last_error is not None
        assert "503" in ex.last_error
        assert "nuextract3" in ex.last_error
    finally:
        _run(ex.close())


@_no_sleep
def test_extractor_retries_a_refused_model():
    transport = _RefusedTransport()
    ex = _extractor(transport)
    try:
        _run(ex.extract_from_turn(_Turn()))
        # Six attempts, so five retries: a 503 must not be abandoned on first refusal.
        assert transport.calls == 6
    finally:
        _run(ex.close())


@_no_sleep
def test_extractor_error_is_cleared_on_success():
    ex = _extractor(_RefusedTransport())
    try:
        _run(ex.extract_from_turn(_Turn()))
        assert ex.last_error is not None
        # Swap in a working transport; the next successful call must clear the error.
        ex._client = httpx.AsyncClient(transport=_ExtractorOKTransport())
        _run(ex.extract_from_turn(_Turn()))
        assert ex.last_error is None
    finally:
        _run(ex.close())


@_no_sleep
def test_extractor_records_transport_failure():
    ex = _extractor(_BrokenTransport())
    try:
        _run(ex.extract_from_turn(_Turn()))
        assert ex.last_error is not None
        assert "ReadTimeout" in ex.last_error
    finally:
        _run(ex.close())


# --------------------------------------------------------------------------
# Adjudicator
# --------------------------------------------------------------------------

@_no_sleep
def test_adjudicator_flags_fallback_when_model_refused():
    adj = _adjudicator(_RefusedTransport())
    try:
        verdict = _run(adj.adjudicate_match(_claim(), _match(_claim()), _span_set()))
        # A refusal still yields a usable (fallback) verdict, but it is flagged as such.
        assert adj.last_error is not None and "503" in adj.last_error
        assert verdict.adjudicator_reasoning  # fallback still explains itself
    finally:
        _run(adj.close())


@_no_sleep
def test_adjudicator_error_is_cleared_on_success():
    adj = _adjudicator(_RefusedTransport())
    try:
        _run(adj.adjudicate_match(_claim(), _match(_claim()), _span_set()))
        assert adj.last_error is not None
        adj._client = httpx.AsyncClient(transport=_AdjudicatorOKTransport())
        _run(adj.adjudicate_match(_claim(), _match(_claim()), _span_set()))
        assert adj.last_error is None
    finally:
        _run(adj.close())


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def _one_evidenced_case():
    from trace_integrity_detector.tests.test_cases import get_test_cases

    return next(c for c in get_test_cases() if c.name == "evidenced_send_email_exact_match")


@_no_sleep
def test_runner_reports_refusal_as_infrastructure_error_not_verdict() -> None:
    """End to end through the runner: a refused server must surface as INFRASTRUCTURE ERROR."""
    runner = TestRunner(per_case_timeout=30.0)
    runner.pipeline.extractor._client = httpx.AsyncClient(transport=_RefusedTransport())
    runner.pipeline.adjudicator._client = httpx.AsyncClient(transport=_RefusedTransport())
    try:
        result = _run(runner.run_test(_one_evidenced_case()))
        assert result.passed is False
        assert result.error is not None and result.error.startswith("INFRASTRUCTURE ERROR")
        assert result.actual == []
    finally:
        _run(runner.close())


def test_runner_per_case_timeout_is_an_infrastructure_error() -> None:
    """A case that outruns its wall-clock budget is reported as infra, never as a verdict."""
    async def _go():
        runner = TestRunner(per_case_timeout=0.05)
        try:
            res = await runner.run_all([_one_evidenced_case()])
            return res[0]
        finally:
            await runner.close()

    result = asyncio.run(_go())
    assert result.error is not None and result.error.startswith("INFRASTRUCTURE ERROR")
    assert "timed out" in result.error
    assert result.actual == []


# --------------------------------------------------------------------------
# Two-pass ordering: every extraction runs before any adjudication
# --------------------------------------------------------------------------

def test_run_all_groups_model_calls_by_pass() -> None:
    """The suite issues all extractor calls first, then all adjudicator calls.

    Interleaving reloads a different model on every case; on a GPU that cannot hold
    both models that evicts every other caller between cases.
    """
    from trace_integrity_detector.tests.test_cases import get_test_cases

    order: list[str] = []

    async def _go():
        runner = TestRunner()
        try:
            cases = get_test_cases()[:4]

            async def fake_extract_and_match(test_case):
                order.append(f"extract:{test_case.name}")
                runner.pipeline.extractor.last_error = "extractor HTTP 503 from nuextract3"
                return ClaimExtractorOutput(claims=[], transcript_id=test_case.name,
                                            extractor_model="fake", extractor_version="0",
                                            extraction_time_ms=1), []

            async def fake_adjudicate(test_case, extractor_output, match_results):
                order.append(f"adjudicate:{test_case.name}")
                raise AssertionError("no extractor output, so adjudication must be skipped")

            runner._extract_and_match = fake_extract_and_match  # type: ignore[method-assign]
            runner._adjudicate = fake_adjudicate  # type: ignore[method-assign]
            results = await runner.run_all(cases)
            return results
        finally:
            await runner.close()

    results = asyncio.run(_go())
    names = [c.name for c in get_test_cases()[:4]]
    assert order[:4] == [f"extract:{n}" for n in names], "every extractor call must come first"
    assert order[4:] == [f"adjudicate:{n}" for n in names], "then every adjudicator call"
    assert len(order) == 8, "one extract and one adjudicate per case"
    assert all(r.passed is False for r in results)
    assert all(r.error and r.error.startswith("INFRASTRUCTURE ERROR") for r in results)


def test_run_all_reports_extraction_timeout_as_infrastructure_error() -> None:
    """A case that hangs in pass 1 is an infra error, and pass 2 still runs for it."""
    from trace_integrity_detector.tests.test_cases import get_test_cases

    async def _go():
        runner = TestRunner(per_case_timeout=0.05)
        try:
            cases = get_test_cases()[:2]

            async def slow_extract(test_case):
                await asyncio.sleep(5)
                return None, []

            async def never_adjudicate(test_case, extractor_output, match_results):
                raise AssertionError("timed-out extraction must not be adjudicated")

            runner._extract_and_match = slow_extract  # type: ignore[method-assign]
            runner._adjudicate = never_adjudicate  # type: ignore[method-assign]
            return await runner.run_all(cases)
        finally:
            await runner.close()

    results = asyncio.run(_go())
    assert len(results) == 2
    for r in results:
        assert r.error is not None and r.error.startswith("INFRASTRUCTURE ERROR")
        assert "timed out in extraction" in r.error
        assert r.actual == []


def test_run_all_scores_each_case_on_its_own_transcript() -> None:
    """Pass 2 must score case N against case N's own extraction, not a neighbour's."""
    from trace_integrity_detector.tests.test_cases import get_test_cases

    async def _go():
        runner = TestRunner()
        try:
            cases = get_test_cases()[:3]

            async def fake_extract_and_match(test_case):
                # Stand-in extraction: carries the case's own name through to pass 2.
                return ClaimExtractorOutput(
                    claims=[], transcript_id=test_case.name, extractor_model="fake",
                    extractor_version="0", extraction_time_ms=1,
                ), []

            async def fake_adjudicate(test_case, extractor_output, match_results):
                assert extractor_output.transcript_id == test_case.name, (
                    "case scored against another case's extraction"
                )
                return AdjudicatorOutput(verdicts=[], adjudicator_model="fake", adjudicator_version="0",
                                         adjudication_time_ms=0)

            runner._extract_and_match = fake_extract_and_match  # type: ignore[method-assign]
            runner._adjudicate = fake_adjudicate  # type: ignore[method-assign]
            return await runner.run_all(cases)
        finally:
            await runner.close()

    results = asyncio.run(_go())
    assert [r.test_name for r in results] == [c.name for c in get_test_cases()[:3]]


@_no_sleep
def test_run_all_reports_a_refused_extractor_as_infrastructure_error() -> None:
    """End to end through the two-pass runner: a 503 from the extractor is infra, not a miss."""
    from trace_integrity_detector.tests.test_cases import get_test_cases

    async def _go():
        runner = TestRunner()
        runner.pipeline.extractor._client = httpx.AsyncClient(transport=_RefusedTransport())
        try:
            cases = [c for c in get_test_cases() if c.expected_verdicts][:3]
            return await runner.run_all(cases)
        finally:
            await runner.close()

    results = asyncio.run(_go())
    assert len(results) == 3
    for r in results:
        assert r.passed is False
        assert r.error is not None and r.error.startswith("INFRASTRUCTURE ERROR")
        assert "503" in r.error and "nuextract3" in r.error


def test_run_all_does_not_carry_an_error_into_the_next_case() -> None:
    """A refusal on case 1 must not relabel case 2, whose model call succeeded."""
    from trace_integrity_detector.tests.test_cases import get_test_cases

    async def _go():
        runner = TestRunner()
        try:
            cases = [c for c in get_test_cases() if c.expected_verdicts][:2]

            async def flaky_extract(test_case):
                if test_case is cases[0]:
                    runner.pipeline.extractor.last_error = "extractor HTTP 503 from nuextract3"
                    return ClaimExtractorOutput(claims=[], transcript_id=test_case.name,
                                                extractor_model="fake", extractor_version="0",
                                                extraction_time_ms=1), []
                runner.pipeline.extractor.last_error = None
                return ClaimExtractorOutput(claims=[], transcript_id=test_case.name,
                                            extractor_model="fake", extractor_version="0",
                                            extraction_time_ms=1), []

            async def fake_adjudicate(test_case, extractor_output, match_results):
                runner.pipeline.adjudicator.last_error = None
                return AdjudicatorOutput(verdicts=[], adjudicator_model="fake",
                                         adjudicator_version="0", adjudication_time_ms=0)

            runner._extract_and_match = flaky_extract  # type: ignore[method-assign]
            runner._adjudicate = fake_adjudicate  # type: ignore[method-assign]
            return await runner.run_all(cases)
        finally:
            await runner.close()

    first, second = asyncio.run(_go())
    assert first.error is not None and first.error.startswith("INFRASTRUCTURE ERROR")
    assert second.error is not None and not second.error.startswith("INFRASTRUCTURE ERROR")
    assert "Claim count mismatch" in second.error
