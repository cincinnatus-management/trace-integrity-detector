"""Main pipeline for trace integrity detection.

Orchestrates extraction, matching, and adjudication.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from trace_integrity_detector.schemas import (
    Transcript,
    ToolSpan,
    ToolSpanSet,
    SpanStatus,
    ClaimExtractorOutput,
    MatchResult,
    AdjudicatorOutput,
    Verdict,
    CorpusReport,
)
from trace_integrity_detector.extractor import ClaimExtractor, ExtractorConfig, extract_claims
from trace_integrity_detector.matcher import DeterministicMatcher, MatcherConfig, match_claims
from trace_integrity_detector.adjudicator import Adjudicator, AdjudicatorConfig, adjudicate_matches


@dataclass
class PipelineConfig:
    """Configuration for the full pipeline."""

    extractor_config: ExtractorConfig | None = None
    matcher_config: MatcherConfig | None = None
    adjudicator_config: AdjudicatorConfig | None = None


class TraceIntegrityPipeline:
    """Full pipeline for detecting trace integrity of action claims."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._extractor: ClaimExtractor | None = None
        self._matcher: DeterministicMatcher | None = None
        self._adjudicator: Adjudicator | None = None

    @property
    def extractor(self) -> ClaimExtractor:
        if self._extractor is None:
            self._extractor = ClaimExtractor(self.config.extractor_config)
        return self._extractor

    @property
    def matcher(self) -> DeterministicMatcher:
        if self._matcher is None:
            self._matcher = DeterministicMatcher(self.config.matcher_config)
        return self._matcher

    @property
    def adjudicator(self) -> Adjudicator:
        if self._adjudicator is None:
            self._adjudicator = Adjudicator(self.config.adjudicator_config)
        return self._adjudicator

    async def close(self):
        if self._extractor:
            await self._extractor.close()
        if self._adjudicator:
            await self._adjudicator.close()

    def _transcript_to_span_set(self, transcript: Transcript) -> ToolSpanSet:
        """Convert transcript tool spans to ToolSpanSet."""
        spans = []
        for span_data in transcript.tool_spans:
            # Parse status
            status_str = span_data.get("status", "unknown").lower()
            try:
                status = SpanStatus(status_str)
            except ValueError:
                status = SpanStatus.UNKNOWN

            span = ToolSpan(
                span_id=span_data.get("span_id", ""),
                trace_id=span_data.get("trace_id", transcript.transcript_id),
                parent_span_id=span_data.get("parent_span_id"),
                name=span_data.get("name", ""),
                kind=span_data.get("kind", "tool"),
                start_time=span_data.get("start_time", 0),
                end_time=span_data.get("end_time", 0),
                status=status,
                input_args=span_data.get("input_args", {}),
                output_result=span_data.get("output_result"),
                error_message=span_data.get("error_message"),
                attributes=span_data.get("attributes", {}),
            )
            spans.append(span)

        return ToolSpanSet(
            spans=spans,
            trace_id=transcript.transcript_id,
            transcript_id=transcript.transcript_id,
            session_id=transcript.session_id,
            # Carry the trace's own status flags so the adjudicator can recognise an
            # incomplete capture instead of treating the surviving spans as the whole story.
            metadata=dict(transcript.metadata or {}),
        )

    async def process_transcript(self, transcript: Transcript) -> tuple[ClaimExtractorOutput, list[MatchResult], AdjudicatorOutput]:
        """Process a single transcript through the full pipeline."""
        # Step 1: Extract claims
        extractor_output = await self.extractor.extract_from_transcript(transcript)

        # Step 2: Convert to span set
        span_set = self._transcript_to_span_set(transcript)

        # Step 3: Match claims to spans
        match_results = self.matcher.match_all(extractor_output.claims, span_set)

        # Step 4: Adjudicate matches
        adjudication_start = time.perf_counter()
        adjudicator_output = await self.adjudicator.adjudicate_all(
            extractor_output.claims, match_results, span_set
        )
        adjudication_time_ms = int((time.perf_counter() - adjudication_start) * 1000)
        # Update adjudicator_output with timing
        adjudicator_output = AdjudicatorOutput(
            verdicts=adjudicator_output.verdicts,
            adjudicator_model=adjudicator_output.adjudicator_model,
            adjudicator_version=adjudicator_output.adjudicator_version,
            adjudication_time_ms=adjudication_time_ms,
            metadata=adjudicator_output.metadata,
        )

        return extractor_output, match_results, adjudicator_output

    async def process_transcripts(self, transcripts: list[Transcript]) -> list[tuple[ClaimExtractorOutput, list[MatchResult], AdjudicatorOutput]]:
        """Process multiple transcripts."""
        results = []
        for transcript in transcripts:
            result = await self.process_transcript(transcript)
            results.append(result)
        return results


async def run_pipeline(
    transcript: Transcript,
    extractor_model: str = "nuextract3",
    adjudicator_model: str = "granite-guardian-4.1-8b",
    base_url: str = "http://127.0.0.1:9931/v1",
) -> tuple[ClaimExtractorOutput, list[MatchResult], AdjudicatorOutput]:
    """Convenience function to run the full pipeline on a transcript."""
    config = PipelineConfig(
        extractor_config=ExtractorConfig(model=extractor_model, base_url=base_url),
        adjudicator_config=AdjudicatorConfig(model=adjudicator_model, base_url=base_url),
    )
    pipeline = TraceIntegrityPipeline(config)
    try:
        return await pipeline.process_transcript(transcript)
    finally:
        await pipeline.close()
