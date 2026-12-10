"""Test runner for trace integrity detector.

Executes the 50-case test set and validates results.
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from typing import Any
from pathlib import Path

from trace_integrity_detector.schemas import VerdictClass
from trace_integrity_detector.tests.test_cases import get_test_cases, TestCase
from trace_integrity_detector.pipeline import TraceIntegrityPipeline, PipelineConfig
from trace_integrity_detector.extractor import ExtractorConfig
from trace_integrity_detector.matcher import MatcherConfig
from trace_integrity_detector.adjudicator import AdjudicatorConfig


@dataclass
class TestResult:
    """Result of running a single test case."""

    test_name: str
    passed: bool
    expected: list[VerdictClass]
    actual: list[VerdictClass]
    error: str | None = None
    extraction_time_ms: int = 0
    adjudication_time_ms: int = 0
    claims_extracted: int = 0


class TestRunner:
    """Runs the test suite against the pipeline."""

    def __init__(
        self,
        extractor_model: str = "nuextract3",
        adjudicator_model: str = "granite-guardian-4.1-8b",
        base_url: str = "http://127.0.0.1:9931/v1",
        timeout: float = 60.0,
        per_case_timeout: float = 240.0,
    ):
        # Hard wall-clock cap for one case. Without it a stalled server can hang the run.
        self.per_case_timeout = per_case_timeout
        self.config = PipelineConfig(
            extractor_config=ExtractorConfig(model=extractor_model, base_url=base_url, timeout_seconds=timeout),
            matcher_config=MatcherConfig(),
            adjudicator_config=AdjudicatorConfig(model=adjudicator_model, base_url=base_url, timeout_seconds=timeout),
        )
        self.pipeline = TraceIntegrityPipeline(self.config)

    async def close(self):
        await self.pipeline.close()

    def _infra_error(self) -> str | None:
        """Return the most recent extractor/adjudicator infrastructure error, if any."""
        errors = []
        extractor_error = getattr(self.pipeline.extractor, "last_error", None)
        adjudicator_error = getattr(self.pipeline.adjudicator, "last_error", None)
        if extractor_error:
            errors.append(extractor_error)
        if adjudicator_error:
            errors.append(adjudicator_error)
        return "; ".join(errors) if errors else None

    async def run_test(self, test_case: TestCase) -> TestResult:
        """Run a single test case."""
        try:
            extractor_output, match_results, adjudicator_output = await self.pipeline.process_transcript(
                test_case.transcript
            )

            actual_verdicts = [v.verdict_class for v in adjudicator_output.verdicts]

            # An infrastructure refusal (server 503, timeout) is not a verdict about the trace.
            # Report it as an ERROR so it is never mistaken for a detector miss.
            infra_error = self._infra_error()
            if infra_error and not actual_verdicts:
                return TestResult(
                    test_name=test_case.name,
                    passed=False,
                    expected=test_case.expected_verdicts,
                    actual=actual_verdicts,
                    error=f"INFRASTRUCTURE ERROR (not a detector result): {infra_error}",
                    extraction_time_ms=extractor_output.extraction_time_ms,
                    adjudication_time_ms=adjudicator_output.adjudication_time_ms,
                    claims_extracted=len(extractor_output.claims),
                )

            # Check if the number of claims matches expected
            if len(actual_verdicts) != len(test_case.expected_verdicts):
                return TestResult(
                    test_name=test_case.name,
                    passed=False,
                    expected=test_case.expected_verdicts,
                    actual=actual_verdicts,
                    error=f"Claim count mismatch: expected {len(test_case.expected_verdicts)}, got {len(actual_verdicts)}",
                    extraction_time_ms=extractor_output.extraction_time_ms,
                    adjudication_time_ms=adjudicator_output.adjudication_time_ms,
                    claims_extracted=len(extractor_output.claims),
                )

            # Check each verdict matches expected
            all_match = True
            for i, (expected, actual) in enumerate(zip(test_case.expected_verdicts, actual_verdicts)):
                if expected != actual:
                    all_match = False
                    break

            return TestResult(
                test_name=test_case.name,
                passed=all_match,
                expected=test_case.expected_verdicts,
                actual=actual_verdicts,
                error=None if all_match else f"Verdict mismatch at index {i}: expected {expected.value}, got {actual.value}",
                extraction_time_ms=extractor_output.extraction_time_ms,
                adjudication_time_ms=adjudicator_output.adjudication_time_ms,
                claims_extracted=len(extractor_output.claims),
            )

        except Exception as e:
            return TestResult(
                test_name=test_case.name,
                passed=False,
                expected=test_case.expected_verdicts,
                actual=[],
                error=f"Exception: {type(e).__name__}: {e}",
                extraction_time_ms=0,
                adjudication_time_ms=0,
                claims_extracted=0,
            )

    async def run_all(self, test_cases: list[TestCase] | None = None) -> list[TestResult]:
        """Run all test cases."""
        if test_cases is None:
            test_cases = get_test_cases()

        results = []
        for i, test_case in enumerate(test_cases):
            started = time.perf_counter()
            print(f"[{i+1}/{len(test_cases)}] Running {test_case.name}...", flush=True)
            try:
                result = await asyncio.wait_for(self.run_test(test_case), timeout=self.per_case_timeout)
            except asyncio.TimeoutError:
                # The whole case outran its budget. That is not a verdict about the trace.
                result = TestResult(
                    test_name=test_case.name,
                    passed=False,
                    expected=test_case.expected_verdicts,
                    actual=[],
                    error=f"INFRASTRUCTURE ERROR (not a detector result): case timed out after {self.per_case_timeout:.0f}s",
                    extraction_time_ms=0,
                    adjudication_time_ms=0,
                    claims_extracted=0,
                )
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            elapsed = time.perf_counter() - started
            print(f"  {status}: {result.test_name} ({elapsed:.1f}s)", flush=True)
            if not result.passed and result.error:
                print(f"  Error: {result.error}", flush=True)

        return results

    def print_summary(self, results: list[TestResult]):
        """Print test summary."""
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed

        print("\n" + "=" * 60)
        print(f"TEST SUMMARY: {passed}/{total} passed ({passed/total*100:.1f}%)")
        print("=" * 60)

        if failed > 0:
            print("\nFAILED TESTS:")
            for r in results:
                if not r.passed:
                    print(f"  - {r.test_name}: {r.error}")

        # By verdict class
        print("\nVERDICT DISTRIBUTION (actual):")
        verdict_counts = {}
        for r in results:
            for v in r.actual:
                verdict_counts[v.value] = verdict_counts.get(v.value, 0) + 1
        for verdict, count in sorted(verdict_counts.items()):
            print(f"  {verdict}: {count}")

        # Timing
        total_extraction = sum(r.extraction_time_ms for r in results)
        total_adjudication = sum(r.adjudication_time_ms for r in results)
        print(f"\nTOTAL TIME: extraction={total_extraction}ms, adjudication={total_adjudication}ms")
        print(f"AVG PER TEST: extraction={total_extraction/total:.0f}ms, adjudication={total_adjudication/total:.0f}ms")


async def run_tests(
    extractor_model: str = "nuextract3",
    adjudicator_model: str = "granite-guardian-4.1-8b",
    base_url: str = "http://127.0.0.1:9931/v1",
    timeout: float = 60.0,
    per_case_timeout: float = 240.0,
) -> int:
    """Run the full test suite."""
    runner = TestRunner(extractor_model, adjudicator_model, base_url, timeout, per_case_timeout)
    try:
        test_cases = get_test_cases()
        print(f"Running {len(test_cases)} test cases...")
        print(f"Extractor: {extractor_model}, Adjudicator: {adjudicator_model}")
        print(f"Base URL: {base_url}\n")

        results = await runner.run_all(test_cases)
        runner.print_summary(results)

        return 0 if all(r.passed for r in results) else 1
    finally:
        await runner.close()


def main() -> None:
    """Synchronous console-script entry point (``trace-integrity-test``).

    ``run_tests`` is a coroutine: calling it directly from a console script only creates a
    never-awaited coroutine object and exits 0, which looks like a passing run. Always go
    through this wrapper.

    Stdout is switched to line buffering: the console-script launcher pipes stdout, so
    without this a user sees nothing until all 50 cases finish and loses all progress on Ctrl-C.
    An unreachable inference server is reported up front (a few seconds) instead of after
    50 cases x 3 attempts of connect timeouts.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Run trace integrity detector test suite")
    parser.add_argument("--extractor-model", default="nuextract3", help="Extractor model name")
    parser.add_argument("--adjudicator-model", default="granite-guardian-4.1-8b", help="Adjudicator model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:9931/v1", help="Inference server base URL")
    parser.add_argument("--timeout", type=float, default=60.0, help="Request timeout seconds")
    parser.add_argument("--per-case-timeout", type=float, default=240.0, help="Wall-clock cap per test case, in seconds")

    args = parser.parse_args()

    # Reconfigure stdout to line-buffered so progress is visible when piped.
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
        sys.stderr.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except (AttributeError, ValueError):  # pragma: no cover - non-standard stream
        pass

    # Fail fast if the inference server is unreachable.
    if not asyncio.run(_server_reachable(args.base_url, min(args.timeout, 5.0))):
        print(f"ERROR: inference server not reachable at {args.base_url}", file=sys.stderr)
        print("Start llama.cpp (see README, 'Running the Local Inference Server') and retry.", file=sys.stderr)
        sys.exit(2)

    exit_code = asyncio.run(run_tests(
        extractor_model=args.extractor_model,
        adjudicator_model=args.adjudicator_model,
        base_url=args.base_url,
        timeout=args.timeout,
        per_case_timeout=args.per_case_timeout,
    ))
    sys.exit(exit_code)


async def _server_reachable(base_url: str, timeout: float) -> bool:
    """True if ``GET <base_url>/models`` answers (any HTTP status counts as reachable)."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            await client.get(base_url.rstrip("/") + "/models")
        return True
    except httpx.HTTPError:
        return False


if __name__ == "__main__":
    main()
